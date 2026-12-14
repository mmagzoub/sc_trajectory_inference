import numpy as np
import numpy.typing as npt
import pandas as pd

import anndata
import scanpy as sc
import cellrank as cr

import matplotlib.pyplot as plt
import seaborn as sns

import sys
sys.path += ['/home/mo/github_projects/vascular_calcification_sc/analysis']
from pseudotime import slurm
import configargparse

import os
import os.path as osp

import pickle
from tqdm import tqdm

from scipy.stats import spearmanr

from pygam import GAM, s, f

#######################################
  ## Pseudotime Differential Expression
#######################################

def sanitize_trajectory(trajectory):
    diffex_label = trajectory.replace(' ', '')
    diffex_label = diffex_label.replace('->', 'TO')
    diffex_label = diffex_label.replace('-', '')
    return diffex_label

def get_trajectory_correlation(ad, trajectory):
    correlation_stats = ad.uns['fate_correlation']
    trajectory_terminal = ad.uns['trajectories']['transitions'].loc[trajectory]['to']
    trajectory_correlation = correlation_stats[correlation_stats.terminal_state == trajectory_terminal]
    trajectory_correlation = trajectory_correlation.drop(columns = 'terminal_state')
    
    return trajectory_correlation

def pseudotime_correlation(
        ad,
        trajectory,
        min_correlation = 0.10,
        alpha_correlation = 0.10
    ):
  
    trajectory_df = sc.get.obs_df(ad, [trajectory])
    trajectory_df = trajectory_df.rename(columns = {trajectory : 'cell_pseudotime'})
    trajectory_df = trajectory_df[~pd.isna(trajectory_df['cell_pseudotime'])]

    gene_correlations = {}
    all_genes = ad.raw.var_names

    for i in tqdm(range(len(all_genes))):
        gene = all_genes[i]
        ge = ad[trajectory_df.index].raw.X[:, i]
        if type(ge) != np.ndarray:
            ge = ge.toarray()
        pseudotime_corr = spearmanr(
            trajectory_df['cell_pseudotime'], 
            ge
        )
        gene_correlations[gene] = {
            'spearman_rho' : pseudotime_corr[0],
            'pval' : pseudotime_corr[1]
        }

    gene_correlations = pd.DataFrame(gene_correlations).T
    gene_correlations['abs_rho'] = abs(gene_correlations['spearman_rho'])

    pass_correlation = gene_correlations['abs_rho'] >= min_correlation
    pass_correlation &= gene_correlations['pval'] < alpha_correlation
    gene_correlations['pass_correlation'] = pass_correlation

    return gene_correlations

###################
# Pseudobulk
###################

def bin_pseudotime(ad, trajectory, n_timepoints = 50, min_cells = 10):
    trajectory_terminal = ad.uns['trajectories']['transitions'].loc[trajectory]['to']
    trajectory_df = ad.uns['fate_probability'][[trajectory_terminal]]
    trajectory_df = trajectory_df.rename(columns = {trajectory_terminal : 'cell_weight'})
    trajectory_df.index = ad.obs_names

    trajectory_df['cell_pseudotime'] = ad.obs[trajectory]
    trajectory_df = trajectory_df[~pd.isna(trajectory_df['cell_pseudotime'])]
    trajectory_df = trajectory_df.sort_values('cell_pseudotime')

    bins = np.linspace(0, 1, num = n_timepoints+1)
    trajectory_df['pseudobulk_bin'] = pd.cut(
        trajectory_df['cell_pseudotime'], 
        bins = bins,
        labels = False,
        include_lowest = True,
        right = True
    )
    trajectory_df['pseudotime_bin'] = trajectory_df['pseudobulk_bin'] / n_timepoints
    # # remove bins with fewer than 10 cells
    bin_n_cells = trajectory_df.value_counts('pseudobulk_bin')
    insufficient_obs = bin_n_cells[bin_n_cells < min_cells].index.tolist()
    trajectory_df = trajectory_df[
        ~np.in1d(trajectory_df['pseudobulk_bin'], insufficient_obs)
    ]
    # # normalize cell weight for each bin
    bin_total_weight = trajectory_df.groupby('pseudobulk_bin').cell_weight.apply(sum)
    norm_weight = trajectory_df['cell_weight'] / bin_total_weight[trajectory_df['pseudobulk_bin']].values
    trajectory_df['cell_weight'] = norm_weight
    
    return trajectory_df

def pseudobulk_trajectory(ad, gene):
    trajectory_bins = ad.obs[['cell_weight', 'cell_pseudotime', 'pseudobulk_bin']].copy()
    gene_df = trajectory_bins.merge(
        sc.get.obs_df(ad, [gene]),
        how = 'left',
        left_index = True,
        right_index = True
    )
    gene_df = gene_df.rename(
        columns = {gene : 'gene_expression'}
    )
    # calculate weighted mean 
    gene_df['weighted_expression'] = gene_df['gene_expression'] * gene_df['cell_weight']
    bin_expression = gene_df.groupby('pseudobulk_bin')['weighted_expression'].agg(sum)

    # calculated weighted std
    dev = (gene_df['gene_expression'].values - bin_expression[gene_df['pseudobulk_bin']])**2
    gene_df['deviation_expression'] = dev.values
    gene_df['deviation_expression'] *= gene_df['weighted_expression']
    bin_variance = gene_df.groupby('pseudobulk_bin')['deviation_expression'].agg(sum)
    bin_precision = 1/np.sqrt(bin_variance)
    bin_precision /= bin_precision.sum()
    bin_precision *= len(bin_precision)

    pseudobulk_df = pd.concat([bin_expression, bin_precision], axis = 1).reset_index()
    pseudobulk_df['pseudotime'] = 1 / 50 * pseudobulk_df['pseudobulk_bin']
    return pseudobulk_df

###################
# Fit GAMs
###################

def fit_gams(ad, n_timepoints = 50):
    gene_models = {}
    # cell_pseudotime = ad.obs['pseudotime']
    # cell_fate = ad.obs['fate_probability']
    # cell_pseudotime.loc[pd.isna(cell_pseudotime)] = np.mean(cell_pseudotime[pd.isna(cell_pseudotime)])
    # cell_fate.loc[pd.isna(cell_fate)] = np.mean(cell_fate[pd.isna(cell_fate)])

    def read_gam_stats(gene_gam):
        gam_stats = gene_gam.statistics_
        return {
            'gam_r_squared' : gam_stats['pseudo_r2']['explained_deviance'],
            # pvalues overinflated
            'gam_p_value' : gam_stats['p_values'][0],
            # logliklihood doesn't seem informative
            'gam_loglikelihood' : gam_stats['loglikelihood']
        }
    
    pseudobulk_matrix = pd.DataFrame(np.zeros((ad.shape[1], 0)))
    # pseudobulk_matrix.columns = np.linspace(0, 1, num = n_timepoints + 1)
    pseudobulk_matrix.index = ad.var_names

    prediction_matrix = pseudobulk_matrix.copy()

    diffex_stats = {}
    for gene in tqdm(ad.var_names):
        pseudobulk_expression = pseudobulk_trajectory(ad, gene)
        my_gam = GAM(s(0, n_splines = 6, spline_order = 3), distribution='normal')
        
        # my_gam.fit(
        #     cell_pseudotime.values.reshape(-1, 1),
        #     gene_exp.values,
        #     weights = cell_fate.values
        # )
        print(pseudobulk_expression.deviation_expression[:5])
        my_gam.fit(
            pseudobulk_expression.pseudotime.values.reshape(-1, 1),
            pseudobulk_expression.weighted_expression.values,
            # weights = pseudobulk_expression.deviation_expression.values
        )
        predicted_expression = my_gam.predict(
            pseudobulk_expression.pseudotime.values.reshape(-1, 1)
        )

        gene_models[gene] = my_gam
        diffex_stats[gene] = read_gam_stats(my_gam)
        pseudobulk_matrix.loc[gene, pseudobulk_expression.pseudotime.values] = pseudobulk_expression.weighted_expression.values
        prediction_matrix.loc[gene, pseudobulk_expression.pseudotime.values] = predicted_expression

    gene_stats = pd.DataFrame(diffex_stats).T
    # gene_stats = [read_gam_stats(gene, gene_models) for gene in ad.var_names]
    # gene_stats = gene_stats.sort_values('gam_r_squared', ascending = False)
    
    return gene_models, gene_stats, pseudobulk_matrix, prediction_matrix

def fit_batch(ad_path, batch_idx):
    ad = anndata.read_h5ad(ad_path)
    batch_dir = osp.dirname(ad_path)
    print(batch_dir)
    trajectory = batch_dir.split('/')[-1]
    diffex_gams, diffex_fits, diffex_pseudobulk, diffex_prediction  = fit_gams(ad)
    diffex_fits.to_csv(
        osp.join(batch_dir, f'diffex_{batch_idx}.csv')
    )
    diffex_pseudobulk.to_csv(
        osp.join(batch_dir, f'pseudobulk_{batch_idx}.csv')
    )
    diffex_prediction.to_csv(
        osp.join(batch_dir, f'spline_{batch_idx}.csv')
    )
    with open(osp.join(batch_dir, f'diffex_{batch_idx}.pkl'), 'wb') as f:
        pickle.dump(diffex_gams, f)

    print(f'n {(diffex_fits.gam_r_squared > 0.25).sum()} diffex')
    print()

    return

def fit_trajectory_diffexs(
    ad,
    n_batches,
    batch_dir,
    n_gb = 8,
    cor_alpha = 0.1,
    min_cor = 0.05
):
    if not osp.isdir(batch_dir):
        os.makedirs(batch_dir)
    
    # fate_statistics = ad.uns['fate_correlation']
    # batch_ids = fate_statistics.groupby('terminal_state').apply(lambda x: np.arange(len(x)) // (len(x) // n_batches + 1))
    # batch_ids = np.hstack(batch_ids)
    # fate_statistics['batch_id'] = batch_ids

    cmds = []
    jobs = []
    trajectories = ad.uns['trajectories']['transitions']
    for i in range(trajectories.shape[0]):
        trajectory = trajectories.index[i]
        diffex_label = trajectory.replace(' ', '')
        diffex_label = diffex_label.replace('->', 'TO')
        diffex_label = diffex_label.replace('-', '')
        terminal_state = trajectories.iloc[i]['to']

        pseudobulk_bins = bin_pseudotime(ad, trajectory)        
        ad_diffex = anndata.AnnData(
            X = ad.raw.X,
            var = ad.raw.var[:],
            obs = pd.DataFrame(index = ad.raw.obs_names)
        )
        ad_diffex = ad_diffex[pseudobulk_bins.index]
        ad_diffex.obs = ad_diffex.obs.merge(
            pseudobulk_bins,
            how = 'inner',
            left_index = True,
            right_index = True
        )

        gene_correlation = ad.uns['pseudotime_corr'][trajectory]
        gene_correlation['gene'] = gene_correlation.index
        gene_correlation = gene_correlation[gene_correlation['abs_rho'] >= min_cor]
        gene_correlation['batch_id'] = np.arange(gene_correlation.shape[0]) % n_batches
        # ad_diffex.obs['fate_probability'] = ad.uns['fate_probability'][terminal_state].values
        # ad_diffex.obs['pseudotime'] = ad.obs[trajectory].values
        # ad_diffex = ad_diffex[~pd.isna(ad_diffex.obs.pseudotime)]

        trajectory_dir =  osp.join(batch_dir, diffex_label)
        if not osp.isdir(trajectory_dir):
            os.makedirs(trajectory_dir)

        print(f'fitting weighted gam model for {trajectory}')
        # gene_correlation = fate_statistics[fate_statistics.terminal_state == terminal_state]

        for j in range(n_batches):
            batch_genes = gene_correlation[gene_correlation.batch_id == j]['gene']
            ad_batch = ad_diffex[:, batch_genes].copy()

            if ad_batch.shape[0] > 0:
                ad_path = osp.join(trajectory_dir, f'ad_{j}.h5ad')
                ad_batch.write_h5ad(ad_path)
                cmd = [
                    "python /home/mo/github_projects/vascular_calcification_sc/analysis/pseudotime/pseudotime_diffex.py",
                    "--analysis diffex",
                    f"--batch_id {j}",
                    f"--path_to_h5ad {ad_path}"
                ]
                cmd = " ".join(cmd)
                cmds += [cmd]
                job = slurm.Job(
                    cmd,
                    name=f"diffex_{diffex_label}_{i}",
                    out_file=osp.join(trajectory_dir, f"diffex_{j}.out"),
                    err_file=osp.join(trajectory_dir, f"diffex_{j}.err"),
                    queue="standard",
                    cpu=4,
                    mem=(n_gb + 1) * 1000,
                )
                jobs += [job]
        
    slurm.multi_run(jobs, verbose=True)

def batch_gather(ad, batch_dir, n_batches):

    trajectories = ad.uns['trajectories']
    trajectory_gams = {}
    trajectory_stats = {}
    trajectory_data = {}
    trajectory_predicted = {}

    trajectories = ad.uns['trajectories']['transitions']
    for i in range(trajectories.shape[0]):
        trajectory = trajectories.index[i]
        diffex_label = trajectory.replace(' ', '')
        diffex_label = diffex_label.replace('->', 'TO')
        diffex_label = diffex_label.replace('-', '')
        
        diffex_dir = osp.join(batch_dir, diffex_label)
        transition_gams = {}
        transition_stats = []
        transition_datapoints = []
        transition_predictions = []

        for batch_idx in range(n_batches):
            batch_stats = pd.read_csv(
                osp.join(diffex_dir,f'diffex_{batch_idx}.csv')
            )
            transition_stats += [batch_stats]

            batch_datapoints = pd.read_csv(
                osp.join(diffex_dir,f'pseudobulk_{batch_idx}.csv')
            )
            transition_datapoints += [batch_datapoints]

            batch_predictions = pd.read_csv(
                osp.join(diffex_dir,f'spline_{batch_idx}.csv')
            )
            transition_predictions += [batch_predictions]


            gam_path = osp.join(diffex_dir, f'diffex_{batch_idx}.pkl')
            with open(gam_path, 'rb') as f:
                transition_gam = pickle.load(f)
                transition_gams.update(transition_gam)
                 
        # transition_gams = dict([pd.DataFrame(d) for d in trajectory_gams])
        trajectory_gams[trajectory] = transition_gams
        trajectory_stats[trajectory] = pd.concat(transition_stats)
        trajectory_data[trajectory] = pd.concat(transition_datapoints).set_index('Unnamed: 0')
        trajectory_predicted[trajectory] = pd.concat(transition_predictions).set_index('Unnamed: 0')

    # del trajectory_gams['foo']

    return trajectory_gams, trajectory_stats, trajectory_data, trajectory_predicted

# ##########################
# Plotting
# ##########################

def plot_pseudotime_heatmap(trajectory_stats, normalized_expression):

    def pseudotime_heatmap(expression_df, ax = None):
        sns.heatmap(
            expression_df,
            cmap = 'Spectral_r',
            center = 0.5,
            vmin = 0,
            vmax = 1,
            ax = ax,
            xticklabels=False,
            yticklabels=False
        )
        ax.set_ylabel('')

    fig, ax = plt.subplots(2, 2, figsize = (10, 10))
    def heatmap_subplot(gene_idx, ax):
        if gene_idx.sum() > 0:
            sorted_genes = trajectory_stats.loc[gene_idx]['gene']
            pseudotime_heatmap(
                normalized_expression.loc[sorted_genes],
                ax
            )

    trajectory_stats = trajectory_stats.sort_values('t_rise')
    sigmoid_up = (trajectory_stats['corr'] > 0) & (trajectory_stats['best_model'] == 'sigmoid')
    sigmoid_down = (trajectory_stats['corr'] < 0) & (trajectory_stats['best_model'] == 'sigmoid')
    impulse_up = (trajectory_stats['corr'] > 0) & (trajectory_stats['best_model'] == 'impulse')
    impulse_down = (trajectory_stats['corr'] < 0) & (trajectory_stats['best_model'] == 'impulse')

    heatmap_subplot(
        sigmoid_up, 
        ax[0, 0]
    )
    heatmap_subplot(
        sigmoid_down, 
        ax[1, 0]
    )
    heatmap_subplot(
        impulse_up, 
        ax[0, 1]
    )
    heatmap_subplot(
        impulse_down, 
        ax[1, 1]
    )

    return fig, ax

def plot_pseudotime_diffex(
        ad,
        trajectory,
        genes
    ):

    expression_df = sc.get.obs_df(ad, [trajectory])
    terminal_state = ad.uns['trajectories']['transitions'].loc[trajectory]['to']
    expression_df['fate_probability'] = -np.log10(ad.uns['fate_probability'][terminal_state].values)
    expression_df = expression_df[~pd.isna(expression_df[trajectory])]

    def bivariate_plot(trajectory, gene, ax):
        expression_df['gene_exp'] = sc.get.obs_df(ad, gene, use_raw = True)
        
        sns.scatterplot(
            x = trajectory,
            y = 'gene_exp',
            hue = 'fate_probability',
            data = expression_df,
            alpha = 0.25,
            palette = 'viridis_r',
            legend = False,
            ax = ax
        )
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.set_title(gene)

    if len(genes) == 1:
        fig, ax = plt.subplots(figsize = (5, 5))
        bivariate_plot(
            ad,
            trajectory,
            genes,
            ax = ax
        )
    else:
        fig, axs = plt.subplots(1, len(genes), figsize = (2.5*len(genes), 2.5))
        for i, g in enumerate(genes):
            bivariate_plot(
                trajectory,
                g,
                ax = axs[i]
            )
       
    plt.show()


    return trajectory_curves

# ##########################
# ##########################

def make_parser():
    parser = configargparse.ArgParser(
        description="Fit CellBender models to identify cell barcodes and remove background noise."
    )
    parser.add_argument(
        "--analysis",
        type=str,
        required=True,
        help='either "diffex" or "sort"',
    )
    parser.add_argument(
        "--path_to_h5ad",
        type=str,
        help="path to the output, concatenated h5ad file."
    )
    parser.add_argument(
        "--batch_id",
        type=int,
        help="index to select genes for parallel execution."
    )
    # parser.add_argument(
    #     "--batch_dir",
    #     type=str,
    #     help="path to folder to save temporary files during parallel execution"
    # )
    # parser.add_argument(
    #     "--transition",
    #     type=str,
    #     help="name of pseudotime transition in anndata object."
    # )
    # parser.add_argument(
    #     "--stats",
    #     type=str,
    #     help="path to cellrank fate corrlation statistics csv."
    # )
    # TODO: Will need this if want to make module in scpipe
    # parser.add_argument(
    #     "--use_slurm",
    #     action="store_true",
    #     help="run jobs through a slurm scheduler. if `False`, runs locally.",
    #     required=False
    # )
    # parser.add_argument(
    #     "--n_gb_mem",
    #     type=int,
    #     default=64,
    #     help="number of GBs of memory per sample for alignment via slurm.",
    #     required=False
    # )

    return parser

def main():
    parser = make_parser()
    args = parser.parse_args()

    if args.analysis == "diffex":
        fit_batch(args.path_to_h5ad, args.batch_id)


if __name__ == "__main__":
    main()
