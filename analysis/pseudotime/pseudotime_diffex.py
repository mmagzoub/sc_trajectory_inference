import numpy as np
import numpy.typing as npt
import pandas as pd

import anndata
import scanpy as sc
import cellrank as cr

import matplotlib.pyplot as plt
import matplotlib.colors as colors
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
    # all_genes = ad.raw.var_names
    all_genes = ad.var_names

    for i in tqdm(range(len(all_genes))):
        gene = all_genes[i]
        # ge = ad[trajectory_df.index].raw.X[:, i]
        ge = ad[trajectory_df.index].X[:, i]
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
    inital_state = ad.uns['trajectories']['transitions'].loc[trajectory]['to']
    terminal_state = ad.uns['trajectories']['transitions'].loc[trajectory]['from']
    # inital_state = ad.uns['trajectories']['state_labels'][trajectory_initial]
    #  = ad.uns['trajectories']['state_labels'][trajectory_terminal]
    
    # trajectory_df = sc.get.obs_df(ad, [f'zscore: {inital_state}', f'zscore: {terminal_state}'])
    trajectory_df = sc.get.obs_df(ad, [f'macrostate_{inital_state}', f'macrostate_{terminal_state}'])
    trajectory_df = trajectory_df.rename(columns = {
        f'macrostate_{inital_state}': 'state_initial',
        f'macrostate_{terminal_state}': 'state_terminal'
    })
    trajectory_df = trajectory_df.div(trajectory_df.max(axis = 1), axis = 0)
    trajectory_df.index = ad.obs_names
    trajectory_df['cell_weight'] = trajectory_df['state_initial'] + trajectory_df['state_terminal']
    trajectory_df['state_ratio'] = trajectory_df['state_terminal'] / trajectory_df['state_initial']

    # trajectory_df = ad.uns['fate_probability'][[trajectory_terminal]]
    # trajectory_df = trajectory_df.rename(columns = {trajectory_terminal : 'cell_weight'})
    # trajectory_df.index = ad.obs_names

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
    trajectory_df['pseudotimepoint'] = trajectory_df['pseudobulk_bin'] / n_timepoints
    trajectory_df['pseudotime_bin'] = [f"T{x:.2f}".rjust(2) for x in trajectory_df['pseudotimepoint']]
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

def pseudobulk_trajectory(ad, gene, exponentiate = True):
    trajectory_bins = ad.obs[['cell_weight', 'cell_pseudotime', 'pseudobulk_bin', 'pseudotimepoint', 'pseudotime_bin']].copy()
    pseudotime_bin = trajectory_bins[['pseudobulk_bin', 'pseudotimepoint', 'pseudotime_bin']]
    n_cells = pseudotime_bin.value_counts()
    pseudotime_bin = pseudotime_bin[~pseudotime_bin.duplicated()]

    gene_df = trajectory_bins.merge(
        sc.get.obs_df(ad, [gene]),
        how = 'left',
        left_index = True,
        right_index = True
    )
    gene_df = gene_df.rename(
        columns = {gene : 'gene_expression'}
    )
    #from log tpm to tpm
    if exponentiate:
        gene_df['gene_expression'] = np.expm1(gene_df['gene_expression'])
    # calculate weighted mean
    gene_df['weighted_expression'] = gene_df['gene_expression'] * gene_df['cell_weight']
    bin_expression = gene_df.groupby('pseudobulk_bin')['weighted_expression'].agg(sum)
    # bin_expression = gene_df.groupby('pseudobulk_bin')['gene_expression'].agg(np.mean)

    # calculated weighted std
    # dev = (gene_df['gene_expression'].values - bin_expression[gene_df['pseudobulk_bin']])**2
    # gene_df['deviation_expression'] = dev.values
    # gene_df['deviation_expression'] *= gene_df['cell_weight']
    # bin_variance = gene_df.groupby('pseudobulk_bin')['deviation_expression'].agg(sum)
    # bin_precision = 1/np.sqrt(bin_variance)
    # # TODO: if we're going to weight each bin by it's percision, 
    # # how do I want to weight bins where all cells have zero expression?
    # bin_precision[bin_precision == np.inf] = bin_precision[bin_precision != np.inf].max()
    # bin_precision /= bin_precision.sum()
    # bin_precision *= len(bin_precision)

    # pseudobulk_df = pd.concat([bin_expression, bin_precision], axis = 1).reset_index()
    pseudobulk_df = bin_expression.reset_index()
    pseudobulk_df = pseudobulk_df.merge(
        pseudotime_bin, 
        how = 'left',
        on = 'pseudobulk_bin'
    )
    # print(pseudobulk_df)
    pseudobulk_df['n_cells'] = n_cells[pseudobulk_df.pseudobulk_bin].values
    return pseudobulk_df

###################
# Fit GAMs
###################

def fit_gams(ad, n_timepoints = 50):
    gene_models = {}
    def read_gam_stats(gene_gam):
        gam_stats = gene_gam.statistics_
        return {
            'gam_r_squared' : gam_stats['pseudo_r2']['explained_deviance'],
            # pvalues overinflated
            'gam_p_value' : gam_stats['p_values'][0],
            # logliklihood doesn't seem informative
            'gam_loglikelihood' : gam_stats['loglikelihood']
        }

    # pseudobulk_matrix = pd.DataFrame(np.zeros((ad.shape[1], n_timepoints + 1)))
    pseudobulk_matrix = pd.DataFrame(np.full((ad.shape[1], n_timepoints + 1), np.nan))

    print(pseudobulk_matrix)
    timepoints = np.linspace(0, 1, num = n_timepoints + 1)
    pseudobulk_matrix.columns = [f"T{x:.2f}".rjust(2) for x in timepoints]
    pseudobulk_matrix.index = ad.var_names
    prediction_matrix = pseudobulk_matrix.copy()

    diffex_stats = {}
    for gene in tqdm(ad.var_names):
        try:
            pseudobulk_expression = pseudobulk_trajectory(ad, gene)
            my_gam = GAM(s(0, n_splines = 6, spline_order = 3), distribution='gamma', link='log')
            # my_gam = GAM(s(0, n_splines = 6, spline_order = 3), distribution='normal')
            # my_gam = GAM(s(0, n_splines = 4, spline_order = 3), distribution='normal')
            
            # print(pseudobulk_expression.deviation_expression[:5])
            my_gam.fit(
                pseudobulk_expression.pseudotimepoint.values.reshape(-1, 1),
                # pseudobulk_expression.gene_expression.values
                pseudobulk_expression.weighted_expression.values,
                # weights = pseudobulk_expression.deviation_expression.values
            )
            predicted_expression = my_gam.predict(
                pseudobulk_expression.pseudotimepoint.values.reshape(-1, 1),
            )

            gene_models[gene] = my_gam
            diffex_stats[gene] = read_gam_stats(my_gam)
            pseudobulk_matrix.loc[gene, pseudobulk_expression.pseudotime_bin.values] = pseudobulk_expression.weighted_expression.values
            # pseudobulk_matrix.loc[gene, pseudobulk_expression.pseudotime_bin.values] = pseudobulk_expression.gene_expression.values
            prediction_matrix.loc[gene, pseudobulk_expression.pseudotime_bin.values] = predicted_expression
        except:
            print(f'model failed for {gene}')

    gene_stats = pd.DataFrame(diffex_stats).T
    # gene_stats = [read_gam_stats(gene, gene_models) for gene in ad.var_names]
    # gene_stats = gene_stats.sort_values('gam_r_squared', ascending = False)
    
    return gene_models, gene_stats, pseudobulk_matrix, prediction_matrix

def fit_batch(ad_path, batch_idx):
    ad = anndata.read_h5ad(ad_path)
    batch_dir = osp.dirname(ad_path)

    if ad.shape[1] > 0:
        diffex_gams, diffex_fits, diffex_pseudobulk, diffex_prediction = fit_gams(ad)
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
    trajectories,
    batch_dir,
    n_batches = 10,
    n_gb = 8,
    cor_alpha = 0.1,
    min_cor = 0.05
):
    if not osp.isdir(batch_dir):
        os.makedirs(batch_dir)
    
    cells_pseudobulk = {
        trajectory: bin_pseudotime(ad, trajectory)
        for trajectory in trajectories
    }
    # genes_correlated = {
    #     trajectory: corr[(corr.abs_rho >= min_cor) & (corr.pval < cor_alpha)]
    #     for trajectory, corr in ad.uns['pseudotime_corr'].items()
    # }
    # genes_correlated = {
    #     trajectory: get_trajectory_correlation(ad, trajectory)
    #     for trajectory in trajectories
    # }
    # genes_correlated = {
    #     trajectory: corr[(corr['qval'] < cor_alpha) & (corr['abs_corr'] >= min_cor)]
    #     for trajectory, corr in genes_correlated.items()
    # }

    cmds = []
    jobs = []
    for trajectory in trajectories:
        print(f'fitting weighted gam model for {trajectory}')
        diffex_label = sanitize_trajectory(trajectory)

        # subset relevant cells and genes for trajectory
        trajectory_cells = cells_pseudobulk[trajectory]
        # trajectory_genes = genes_correlated[trajectory]
        trajectory_genes = pd.DataFrame()
        trajectory_genes.index = ad.raw.var_names
        trajectory_genes['gene'] = trajectory_genes.index
        trajectory_genes['batch_id'] = np.arange(trajectory_genes.shape[0]) % n_batches
        # make adata
        ad_raw = ad.raw
        ad_raw = ad_raw[trajectory_cells.index, trajectory_genes.gene].copy()
        ad_diffex = anndata.AnnData(
            X = ad_raw.X,
            var = ad_raw.var[:],
            obs = trajectory_cells
        )

        trajectory_dir = osp.join(batch_dir, diffex_label)
        if not osp.isdir(trajectory_dir):
            os.makedirs(trajectory_dir)
        
        for i in range(n_batches):
            ad_path = osp.join(trajectory_dir, f'ad_{i}.h5ad')

            batch_genes = trajectory_genes[trajectory_genes.batch_id == i]['gene']
            ad_batch = ad_diffex[:, batch_genes].copy()
            ad_batch.write_h5ad(ad_path)

            cmd = [
                "python /home/mo/github_projects/vascular_calcification_sc/analysis/pseudotime/pseudotime_diffex.py",
                "--analysis diffex",
                f"--batch_id {i}",
                f"--path_to_h5ad {ad_path}"
            ]
            cmd = " ".join(cmd)
            cmds += [cmd]
            job = slurm.Job(
                cmd,
                name=f"diffex_{diffex_label}_{i}",
                out_file=osp.join(trajectory_dir, f"diffex_{i}.out"),
                err_file=osp.join(trajectory_dir, f"diffex_{i}.err"),
                queue="standard",
                cpu=1,
                mem=(n_gb) * 1000,
            )
            jobs += [job]
        
    slurm.multi_run(jobs, verbose=True)

def batch_gather(ad, batch_dir, n_batches):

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

    diffex_model = {
        'stats': trajectory_stats,
        'gams' : trajectory_gams
    }

    diffex_data = {
        'pseudobulk': trajectory_data,
        'spline' : trajectory_predicted
    }

    return diffex_model, diffex_data 

def trajectory_diffex_results(
        ad,
        trajectories,
        diffex_model,
        diffex_data,
        min_rsquared = 0.10,
        min_fc = np.log(1.50)
):
    trajectory_statistics = {}
    trajectory_norm_pseudobulk = {}
    trajectory_norm_splines = {}

    for trajectory in trajectories:
        trajectory_stats = diffex_model['stats'][trajectory]
        trajectory_stats = trajectory_stats.set_index('Unnamed: 0', drop = False)
        # correlation_df = ad.uns['pseudotime_corr'][trajectory]
        # trajectory_stats = trajectory_stats.merge(
        #     correlation_df, 
        #     how = 'inner', 
        #     left_index = True,
        #     right_index = True
        #     )

        trajectory_pseudobulk = diffex_data['pseudobulk'][trajectory]
        trajectory_pseudobulk = trajectory_pseudobulk.loc[trajectory_stats.index]
        trajectory_stats['max_expression'] = trajectory_pseudobulk.apply(np.nanmax, axis = 1)
        trajectory_stats['min_expression'] = trajectory_pseudobulk.apply(np.nanmin, axis = 1)
        trajectory_stats['tzero_expression'] = trajectory_pseudobulk.iloc[:, 0].values
        pseudotime_FC = np.log1p(trajectory_stats.max_expression) - np.log1p(trajectory_stats.min_expression)
        trajectory_stats['abs_logFC'] = np.abs(pseudotime_FC)
       
        cellrank_corr = get_trajectory_correlation(ad, trajectory)
        cellrank_corr = cellrank_corr.rename(columns = {'corr' : 'cellrank_corr', 'qval' : 'cellrank_qval'})
        cellrank_corr = cellrank_corr.set_index('gene')
        cellrank_corr[['cellrank_corr', 'cellrank_qval']]
        trajectory_stats = trajectory_stats.merge(
            cellrank_corr, 
            how = 'left', 
            left_index = True,
            right_index = True
        )

        # select diffex genes
        # diffex_genes = trajectory_stats[(trajectory_stats['gam_r_squared'] >= min_rsquared) & (trajectory_stats['abs_logFC'] >= min_fc)].index
        # corr_genes =  trajectory_stats[~pd.isna(trajectory_stats['gam_r_squared'])].index
        # ad_raw = ad.raw
        # ad_raw = ad_raw[ad.obs_names, corr_genes].copy()
        # ad_corr = anndata.AnnData(
        #     X = ad_raw.X,
        #     obs = ad.obs,
        #     var = ad_raw.var[:],
        # )
        # pseudotime_corr = pseudotime_correlation(
        #     ad_corr,
        #     trajectory,
        #     min_correlation = 0,
        #     alpha_correlation = 1
        # )
        # # print(pseudotime_corr)
        # # pseudotime_corr['Unnamed: 0'] = pseudotime_corr.index
        # trajectory_stats = trajectory_stats.merge(
        #     pseudotime_corr,
        #     how = 'left',
        #     left_index = True,
        #     right_index = True
        # )

        # trajectory_stats['logFC'] = trajectory_stats['abs_logFC']
        # trajectory_stats.loc[trajectory_stats.cellrank_corr < 0, 'logFC'] = -1 * trajectory_stats.loc[trajectory_stats.cellrank_corr < 0]['logFC']
        # trajectory_stats.loc[trajectory_stats.spearman_rho < 0, 'logFC'] = -1 * trajectory_stats.loc[trajectory_stats.spearman_rho < 0]['logFC']
        trajectory_statistics[trajectory] = trajectory_stats

      
        def normalize_timecourse(expression_matrix):
            normalized_matrix = expression_matrix
            # normalized_matrix = expression_matrix.loc[diffex_genes]
            # normalized_matrix = expression_matrix.subtract(expression_matrix.iloc[:,0], axis = 0)
            # normalized_matrix = normalized_matrix.iloc[:, 1:normalized_matrix.shape[1]]
            normalized_matrix = normalized_matrix.div(abs(normalized_matrix).max(axis = 1), axis = 0)
            # normalized_matrix = normalized_matrix.dropna()

            return normalized_matrix
        
        trajectory_norm_pseudobulk[trajectory] = normalize_timecourse(diffex_data['pseudobulk'][trajectory])
        trajectory_norm_splines[trajectory] = normalize_timecourse(diffex_data['spline'][trajectory])

    norm_expression = {
        'pseudobulk': trajectory_norm_pseudobulk,
        'spline': trajectory_norm_splines
    }

    return trajectory_statistics, norm_expression

# ##########################
# Impulse Sorting
# ##########################

def run_impulse_fits(trajectory, github_dir, diffex_dir):
    trajectory_label = sanitize_trajectory(trajectory)

    def prepare_impulse_data(github_dir, pseudotime_dir, trajectory_label, impulse_batches):
        tidy_input = [
            '. /scratch3/mo/singlecell/sc_env/init_mamba.bashrc',
            'micromamba activate impulse_env',
            f'Rscript {github_dir}/tidy_pseudotimecourse.R -o {pseudotime_dir} -t {trajectory_label} -n {impulse_batches}'
        ]
        tidy_input = ' && '.join(tidy_input)
        job = slurm.Job(
            tidy_input,
            name=f"impulse_tidy",
            out_file=osp.join(pseudotime_dir, f"impulse_tidy_input.out"),
            err_file=osp.join(pseudotime_dir, f"impulse_tidy_input.err"),
            queue="standard",
            cpu=4,
            mem=4000,
        )
        slurm.multi_run([job], verbose=True)

    def fit_impulse_batches(github_dir, pseudotime_dir, trajectory_label, impulse_batches):
        jobs = []
        for batch_id in range(impulse_batches):
        # for batch_id in [57, 81, 68]:
            impulse_batch = [
                '. /scratch3/mo/singlecell/sc_env/init_mamba.bashrc',
                'micromamba activate impulse_env',
                f'Rscript {github_dir}/fit_impulses.R -o {pseudotime_dir} -t {trajectory_label} -i {batch_id}',
            ]
            impulse_batch = ' && '.join(impulse_batch)
            job = slurm.Job(
                impulse_batch,
                name=f"impulse_fit_{batch_id}",
                out_file=osp.join(pseudotime_dir, f"impulse_fit_{batch_id}.out"),
                err_file=osp.join(pseudotime_dir, f"impulse_fit_{batch_id}.err"),
                queue="standard",
                cpu=4,
                mem=1000,
            )
            jobs += [job]

        slurm.multi_run(jobs, verbose=True)

    def gather_impulse_fits(github_dir, pseudotime_dir, trajectory_label, impulse_batches):
        tidy_input = [
            '. /scratch3/mo/singlecell/sc_env/init_mamba.bashrc',
            'micromamba activate impulse_env',
            f'Rscript {github_dir}/read_fits.R -o {pseudotime_dir} -t {trajectory_label} -n {impulse_batches}'
        ]
        tidy_input = ' && '.join(tidy_input)
        job = slurm.Job(
            tidy_input,
            name=f"impulse_read",
            out_file=osp.join(pseudotime_dir, f"impulse_read_output.out"),
            err_file=osp.join(pseudotime_dir, f"impulse_read_output.err"),
            queue="standard",
            cpu=4,
            mem=4000,
        )
        slurm.multi_run([job], verbose=True)

    prepare_impulse_data(github_dir, diffex_dir, trajectory_label, impulse_batches)
    fit_impulse_batches(github_dir, diffex_dir, trajectory_label, impulse_batches)
    gather_impulse_fits(github_dir, diffex_dir, trajectory_label, impulse_batches)

# ##########################
# Plotting
# ##########################

def top_genes(
        sort_df, 
        n_annot = 5,
        sort = 'gam_r_squared',
        sign = 'logFC', 
        min_fc = np.log(1.50), 
        min_rsquared =  0.25,
    ):
    pass_df = sort_df[sort_df['gam_r_squared'] >= min_rsquared]
    up_df = pass_df.loc[pass_df[sign] > 0].sort_values(sort, ascending = False)
    down_df = pass_df.loc[pass_df[sign] < 0].sort_values(sort, ascending = False)

    pass_df = pd.concat([up_df.iloc[:n_annot], down_df.iloc[:n_annot]])

    # pass_df = pass_df.sort_values(sort)
    # pass_df = pass_df.iloc[
    #     np.hstack([np.arange(n_annot), -1*np.arange(n_annot)])
    # ]

    return pass_df

def plot_volcano(
    volcano_df,
    x,
    y, 
    annot = None,
    x_threshold = np.log(1.50),
    y_threshold = 0.25,
    n_annot = 5,
    title = None,
    ax = None
):
    # volcano_df = volcano_df.dropna()
    volcano_df = volcano_df[~pd.isna(volcano_df[y])]
    if ax is None:
        fig, ax = plt.subplots(figsize = (5, 5))
    ax.scatter(
        x,
        y,
        data = volcano_df,
        linestyle='',
        marker='o',
        alpha = 0.10
    )
    xmin, xmax = np.nanmin(volcano_df[x]), np.nanmax(volcano_df[x])
    ymax = np.nanmax(volcano_df[y])

    # ax.set_ylim(0.25, ymax)
    ax.vlines(x = 0, ymin = 0, ymax = ymax, color = 'black', linewidth = 3)
    ax.hlines(y = 0, xmin = xmin, xmax = xmax, color = 'black', linewidth = 3)
    ax.hlines(y = y_threshold, xmin = xmin, xmax = xmax, color = 'red', linestyle = '--')
    ax.vlines(x = x_threshold, ymin = 0, ymax = ymax, color = 'red', linestyle = '--')
    ax.vlines(x = -1*x_threshold, ymin = 0, ymax = ymax, color = 'red', linestyle = '--')

    if annot:
        annot_df = top_genes(volcano_df, n_annot=n_annot, sign = 'effective_logFC')
        for i in range(annot_df.shape[0]):
            ax.text(
                x = annot_df.iloc[i][x],
                y = annot_df.iloc[i][y],
                s = annot_df.iloc[i][annot],
            )

    ax.set_title(title)

def plot_pseudotime_heatmap(trajectory_stats, norm_expression, trajectory):

    def get_divider(x):
        divider = None
        if ('sigmoid' in x.best_model.tolist()) & ('impulse' in x.best_model.tolist()):
            divider = (np.arange(x.shape[0])[x.best_model == 'sigmoid']).min()
        return divider
            
    def pseudotime_heatmap(trajectory_diffex, divider = None, ax = None, fc = False):
        if ax is None:
            fig, ax = plt.subplots(figsize = (5, 5))

        if fc:
            trajectory_fc = trajectory_diffex.copy()
            baseline_expression = np.expm1(trajectory_stats.loc[trajectory_fc.index]['initial_expression'])
            trajectory_fc = trajectory_fc.subtract(baseline_expression, axis = 0)
            max_fc = np.abs(trajectory_fc).max(axis = 1)
            trajectory_fc = trajectory_fc.div(max_fc, axis = 0)
            sns.heatmap(
                trajectory_fc,
                cmap = 'Spectral_r',
                vmax = 1,
                center = 0,
                vmin = -1,
                xticklabels=False,
                yticklabels=False,
                ax = ax,
                cbar=False
            )
        else:
            trajectory_diffex = trajectory_diffex.subtract(trajectory_diffex.min(axis = 1), axis = 0)
            trajectory_diffex = trajectory_diffex.div(trajectory_diffex.max(axis = 1), axis = 0)
            sns.heatmap(
                trajectory_diffex,
                cmap = 'viridis',
                vmin = 0,
                vmax = 1,
                xticklabels=False,
                yticklabels=False,
                ax = ax,
                cbar=False
            )

        # if divider is not None:
        #     ax.hlines(
        #         xmin = 0, 
        #         xmax = divider, 
        #         y = trajectory_diffex.shape[1],
        #         color = 'black',
        #         linewidth = 5
        #     )

    trajectory_stats = trajectory_stats.sort_values('t_rise')
    trajectory_stats = trajectory_stats.sort_values('best_model', ascending = False)
    # trajectory_up = trajectory_stats[trajectory_stats.spearman_rho > 0]
    # trajectory_down = trajectory_stats[trajectory_stats.spearman_rho < 0]
    trajectory_up = trajectory_stats[trajectory_stats.effective_logFC > 0]
    trajectory_down = trajectory_stats[trajectory_stats.effective_logFC < 0]

    trajectory_spline = norm_expression['spline'][trajectory]
    trajectory_pseudobulk = norm_expression['pseudobulk'][trajectory]

    fig, axs = plt.subplots(2, 2, figsize = (10, 10))
    pseudotime_heatmap(
        trajectory_pseudobulk.loc[trajectory_up.index],
        get_divider(trajectory_up),
        axs[0, 0]
    )
    pseudotime_heatmap(
        trajectory_pseudobulk.loc[trajectory_down.index],
        get_divider(trajectory_down),
        axs[1, 0]
    )
    pseudotime_heatmap(
        trajectory_spline.loc[trajectory_up.index],
        get_divider(trajectory_up),
        axs[0, 1]
    )
    pseudotime_heatmap(
        trajectory_spline.loc[trajectory_down.index],
        get_divider(trajectory_down),
        axs[1, 1]
    )
    fig.suptitle(trajectory)
    fig.tight_layout()

    fig, axs = plt.subplots(2, 2, figsize = (10, 10))
    pseudotime_heatmap(
        trajectory_pseudobulk.loc[trajectory_up.index],
        get_divider(trajectory_up),
        axs[0, 0],
        fc = True
    )
    pseudotime_heatmap(
        trajectory_pseudobulk.loc[trajectory_down.index],
        get_divider(trajectory_down),
        axs[1, 0],
        fc = True
    )
    pseudotime_heatmap(
        trajectory_spline.loc[trajectory_up.index],
        get_divider(trajectory_up),
        axs[0, 1],
        fc = True
    )
    pseudotime_heatmap(
        trajectory_spline.loc[trajectory_down.index],
        get_divider(trajectory_down),
        axs[1, 1],
        fc = True
    )
    fig.suptitle(trajectory)
    fig.tight_layout()

def plot_pseudotime_diffex(
        ad,
        trajectory,
        genes,
        spline_expression,
        diffex_data,
        save_dir = None
    ):

    def gene_spline(spline_matrix, trajectory, gene):
        spline_df = pd.DataFrame(
            spline_matrix.loc[gene]
        ).reset_index()
        spline_df.columns = [trajectory, 'gene_exp']
        # tzero_offset = pseudobulk_df.loc[gene][0]
        # spline_df['gene_exp'] += tzero_offset
        return spline_df

    expression_df = sc.get.obs_df(ad, [trajectory])
    terminal_state = ad.uns['trajectories']['transitions'].loc[trajectory]['to']
    expression_df['fate_probability'] = -np.log10(ad.uns['fate_probability'][terminal_state].values)
    expression_df = expression_df[~pd.isna(expression_df[trajectory])]

    def bivariate_plot(ad, trajectory, gene):
        expression_df['gene_exp'] = sc.get.obs_df(ad, gene, use_raw = True)
        sns.scatterplot(
            x = trajectory,
            y = 'gene_exp',
            data = expression_df,
            alpha = 0.25,
            legend = False,
            # hue = 'fate_probability',
            # hue_norm=colors.LogNorm(),
            # vmin = 0,
            # vmax = 1,
            # palette = 'viridis_r',
            # ax = ax
        )

        spline_df = gene_spline(
            spline_expression,
            trajectory,
            gene
        )
        spline_df[trajectory] = spline_df[trajectory].apply(lambda x: x.replace('T', ''))
        spline_df[trajectory] = spline_df[trajectory].astype(np.float32)
        sns.lineplot(
            x = trajectory,
            y = 'gene_exp',
            linewidth = 2.5,
            color = 'red',
            data = spline_df,
            # ax = ax
        )
        


    for gene in genes:
        fig, ax = plt.subplots(figsize = (5, 5))
        bivariate_plot(
            ad,
            trajectory,
            gene,
        )
        ax.set_xlabel('pseudotime')
        ax.set_ylabel('log1p(CPM)')
        ax.set_title(gene)
        ax.set_title(gene, y = 1.10)
        plt.savefig(osp.join(save_dir, f'{gene}.png'))
        plt.close()

    # if len(genes) == 1:
    #     fig, ax = plt.subplots(figsize = (5, 5))
    #     bivariate_plot(
    #         ad,
    #         trajectory,
    #         genes,
    #         ax = ax
    #     )
    #     fig.suptitle(trajectory, y = 1.10)
    # else:
    #     fig, axs = plt.subplots(1, len(genes), figsize = (5*len(genes), 5))
    #     for i, g in enumerate(genes):
    #         bivariate_plot(
    #             trajectory,
    #             g,
    #             ax = axs[i]
    #         )
    #     fig.suptitle(trajectory, y = 1.10)
    
    # plt.show()

# ##########################
# Output Results
# ##########################

def tidy_results(trajectory, trajectory_statistics, norm_expression, diffex_dir):
    trajectory_label = sanitize_trajectory(trajectory)
    trajectory_impulse = pd.read_csv(
        osp.join(diffex_dir, trajectory_label, 'impulse.csv')
    )
    trajectory_impulse = trajectory_impulse.set_index('mouse_gene')

    trajectory_stats = trajectory_statistics[trajectory]
    trajectory_stats = trajectory_stats.set_index('Unnamed: 0', drop = False)
    trajectory_stats = trajectory_stats.merge(
        trajectory_impulse,
        how = 'inner',
        left_index = True,
        right_index = True
    )
    
    #############
    out_df = trajectory_stats.copy()
    out_df = out_df.drop(columns = ['tzero_expression', 'abs_logFC', 'gam_loglikelihood', 'cellrank_qval', 'abs_corr'])
    # 'pass_correlation', 'pval', 'abs_rho', 'tzero_offset'
    out_df = out_df.rename(
        columns = {
            'Unnamed: 0' : 'gene',
            'logFC' : 'total_logFC',
            'cellrank_corr': 'terminal_state_rho',
            'spearman_rho' : 'pseudotime_rho',
            # 'v_inter': 'initial_expression',
            }
    )
    out_df['max_expression'] = np.log1p(out_df['max_expression'])
    out_df['min_expression'] = np.log1p(out_df['min_expression'])
    out_df['initial_expression'] = np.log1p(norm_expression['spline'][trajectory]['T0.00'])
    out_df['terminal_expression'] = np.log1p(norm_expression['spline'][trajectory]['T0.98'])
    out_df['effective_logFC'] = out_df['terminal_expression'] - out_df['initial_expression']
    out_df.loc[out_df.effective_logFC > 0, 'total_logFC'] = out_df['max_expression'] - out_df['min_expression']
    out_df.loc[out_df.effective_logFC < 0, 'total_logFC'] = out_df['min_expression'] - out_df['max_expression']
    out_df = out_df.sort_values('gam_r_squared', ascending = False)
    out_df = out_df[
        [
            'gene',
            'gam_r_squared',
            'gam_p_value', 
            'terminal_state_rho',
            # 'pseudotime_rho',
            'best_model',
            't_rise',
            'rate',
            'v_inter',
            'v_final',
            't_fall',
            'initial_expression',
            'terminal_expression',
            'effective_logFC',
            'min_expression',
            'max_expression',
            'total_logFC'
        ]
    ]

    plot_pseudotime_heatmap(
        out_df,
        norm_expression,
        trajectory
    )

    return out_df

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
