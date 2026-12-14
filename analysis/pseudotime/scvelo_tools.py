import os.path as osp
import os
import warnings
import tqdm as tqdm

import pandas as pd
import numpy as np
from scipy import sparse
# from skimage.filters import threshold_otsu
from scipy.stats import rankdata
from scipy import stats
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm

from matplotlib.colors import LogNorm, PowerNorm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import seaborn as sns

import anndata
import scanpy as sc
import scvelo as scv
from scvelo.core import invert, SplicingDynamics

import io
import sys
sys.path += ['/home/mo/github_projects/vascular_calcification_sc/analysis']
from pseudotime import slurm
import configargparse

pt_size = 30

SCVELO_VARS = [
    # 'scvelo_batch',
    'fit_alpha',
    'fit_beta',
    'fit_gamma',
    'fit_t_',
    'fit_scaling',
    'fit_std_u',
    'fit_std_s',
    'fit_likelihood',
    'fit_u0',
    'fit_s0',
    'fit_pval_steady',
    'fit_steady_u',
    'fit_steady_s',
    'fit_variance',
    'fit_alignment_scaling',
    'fit_r2',
    # 'velocity_genes'
]
GLOBAL_FLAG = 'all'

#######################################
 ## scvelo custom plots
#######################################

#TODO: this isnt working
def center_cmap(cmap, vmin, vmax):
    cdict = {
        'red': [],
        'green': [],
        'blue': [],
        'alpha': []
    }

    reg_index = np.linspace(0, 1, 257)
    shift_index = np.hstack([

        np.linspace(0.0, 0.5, 128, endpoint=False),
        np.linspace(0.5, 1.0, 129, endpoint=True)
    ])

    for ri, si in zip(reg_index, shift_index):
        r, g, b, a = cmap(ri)
        # Adjust the values according to the vmin and vmax
        cdict['red'].append((si, r, r))
        cdict['green'].append((si, g, g))
        cdict['blue'].append((si, b, b))
        cdict['alpha'].append((si, a, a))

    return mcolors.LinearSegmentedColormap('centered_cmap', cdict)

def plot_splicing_kinetics(ad, gene, ax):
    spliced_reads = sc.get.obs_df(ad, keys = gene, layer = 'Ms')
    unspliced_reads = sc.get.obs_df(ad, keys = gene, layer = 'Mu')

    # scaled so 1 is steady state expression
    latent_time = sc.get.obs_df(ad, keys = gene, layer = 'fit_t')
    switching_time = ad.var.loc[gene, 'fit_t_']
    ad.obs['latent_time'] = latent_time / switching_time

    # scatter plot showing splicing dynamics versus latent time
    ax.scatter(
        x = latent_time,
        y = spliced_reads,
        alpha = 0.05,
        color = 'tab:blue'
    )
    ax.scatter(
        x = latent_time,
        y = unspliced_reads,
        alpha = 0.05,
        color = 'tab:orange'
    )
    ax.vlines(
        x = switching_time, 
        ymin = 0, 
        ymax = max(spliced_reads.max(), unspliced_reads.max()),
        color = 'black',
        linestyle = '--'
    )
    # lowess_spliced = sm.nonparametric.lowess(spliced_reads, latent_time, frac = 0.05)
    # lowess_unspliced = sm.nonparametric.lowess(unspliced_reads, latent_time, frac = 0.05)
    # ax.plot(
    #     lowess_spliced[:, 0],
    #     lowess_spliced[:, 1],
    #     color = 'tab:blue',
    #     linewidth = 2
    # )
    # ax.plot(
    #     lowess_unspliced[:, 0],
    #     lowess_unspliced[:, 1],
    #     color = 'tab:orange',
    #     linewidth = 2
    # )

def plot_phase_diagram(ad, gene, ax = None, nbins = 100, color = 'Celltype', plot = 'scatter'):
    
    if ax is None:
        fig, ax = plt .subplots(1, 1, figsize = (5,5))
    if plot == "density":
        ax.hexbin(
            sc.get.obs_df(ad, keys = gene, layer = 'Ms'), 
            sc.get.obs_df(ad, keys = gene, layer = 'Mu'), 
            gridsize = nbins,
            norm = LogNorm(vmin = 1),
            # norm = PowerNorm(gamma=0.25),
            mincnt = 1
        )
        # scv.pl.scatter(
        #     ad,
        #     gene,
        #     color = None,
        #     ax = ax,
        #     show = False,
        #     title = gene,
        # )

    
    if plot == 'scatter':
        
        ad.obs['plot_color'] = sc.get.obs_df(ad, keys = gene, layer = 'velocity')
        color_norm = mcolors.TwoSlopeNorm(
            vmin = min(ad.obs['plot_color'].min(), -0.01), 
            vcenter = 0,
            vmax =  max(ad.obs['plot_color'].max(), 0.01)
        )
        scv.pl.scatter(
            ad,
            gene,
            color = 'plot_color',
            ax = ax,
            show = False,
            title = gene,
            cmap = 'coolwarm',
            norm = color_norm,
        )
        # sns.scatterplot(
        #     x = sc.get.obs_df(ad, keys = gene, layer = 'Ms'),
        #     y = sc.get.obs_df(ad, keys = gene, layer = 'Mu'),
        #     hue = ad.obs['plot_color'],
        #     cmap = 'coolwarm',
        #     vcenter = 0,
        #     edgecolor = None
        # )

    if ax is None:
        plt.show()

def plot_splicing_dynamics(
    ads_scvelo,
    scv_celltype,
    fit_likelihoods,
    diff_genes,
    top_n = 5
):
    likes = fit_likelihoods.loc[diff_genes]
    top_genes = likes.sort_values(f'fit_likelihood_all', ascending = False).index

    scv_global = ads_scvelo[GLOBAL_FLAG].copy()
    # scv_global = scv_global[scv_celltype.obs_names]

    for i, gene in enumerate(top_genes[:top_n]):
        # TODO manually match axis between subplots
        fig1, ax = plt.subplots(2, 2, figsize = (5, 5))

        scv_celltype.obs['plot_color'] = sc.get.obs_df(scv_celltype, keys = gene, layer = 'velocity')
        scv_global.obs['plot_color'] = sc.get.obs_df(scv_global, keys = gene, layer = 'velocity')

        original_cmap = plt.get_cmap('coolwarm')
        centered_cmap = center_cmap(
            original_cmap, 
            min(scv_global.obs['plot_color'].min(), -1e-5), 
            scv_global.obs['plot_color'].max()
        )
        scv_global.obs.loc[np.in1d(scv_global.obs_names, scv_celltype.obs_names), 'plot_color'] = np.nan
        
        # Compare phase diagram fits
        scv.pl.scatter(
            scv_global,
            gene,
            color = 'plot_color',
            ax = ax[0, 0],
            show = False,
            title = gene,
            cmap = centered_cmap,
            size = pt_size
        )
        scv.pl.scatter(
            scv_celltype,
            gene,
            color = 'plot_color',
            ax = ax[1, 0],
            show = False,
            title = gene,
            cmap = centered_cmap,
            size = pt_size
        )
        # Compare splicing dynamics versus latent time
        plot_splicing_kinetics(
            scv_global[np.in1d(scv_global.obs_names, scv_celltype.obs_names)],
            gene,
            ax = ax[0, 1]
        )
        plot_splicing_kinetics(
            scv_celltype,
            gene,
            ax = ax[1, 1]
        )

def plot_gene_kinetics(ad, gene, layer):
    fig, ax = plt.subplots(3, 2, figsize = (7.5, 12))

    # unspliced to spliced ratio
    plot_phase_diagram(ad, gene = gene, ax = ax[0, 0], plot = 'scatter')

    # scatter plot showing spliced unpliced reads versus latent time
    plot_splicing_kinetics(ad, gene, ax = ax[0, 1])

    # umap showing latent time and gene expression
    time_min = np.percentile(ad.obs['latent_time'], 5)
    time_max = np.percentile(ad.obs['latent_time'], 95)
    # adjust so don't cross midway line
    time_min = min(0.95, time_min)
    time_max = max(1.05, time_max)
    sc.pl.umap(
        ad,
        color = 'latent_time',
        size = pt_size,
        title = 'latent time',
        ax = ax[1, 0],
        show = False,
        cmap = 'coolwarm_r',
        vcenter = 1,
        vmin = time_min, 
        vmax = time_max
    )
    sc.pl.umap(
        ad,
        color = gene,
        layer = layer,
        size = pt_size,
        title = 'expression',
        ax = ax[1, 1],
        show = False
    )


    # Violin plots showing dynamics versus gene expression among celltypes
    sc.pl.violin(
        ad,
        keys = 'latent_time',
        groupby = 'Celltype',
        ax = ax[2, 0],
        show = False,
        stripplot = False,
        rotation = 90
    )
    ax[2, 0].hlines(
        y = 1,
        xmin = 0,
        xmax = len(ad.obs['Celltype'].unique()) - 1,
        color = 'black',
        linestyle = '--'
    )
    ax[2, 0].set_title('latent time x celltype')
    sc.pl.violin(
        ad,
        keys = gene,
        layer = layer,
        groupby = 'Celltype',
        ax = ax[2, 1],
        show = False,
        stripplot = False,
        rotation = 90
    )
    ax[2, 1].set_title('expression x celltype')
    fig.tight_layout()
    plt.show()

def plot_metric_heatmap(
    metric, 
    celltype_metrics,
    z_score = None,
    drop_all = False,
    sort_genes = None,
    fillna = 0,
    norm = False,
    log_norm = False
    ):
    
    metric_df = get_scvelo_metric(metric, celltype_metrics, drop_all = drop_all)
    metric_df = metric_df.rename(
        columns = {
            c:c.replace(f'{metric}_', '') 
            for c in metric_df.columns
        }
    )
    if norm:
        metric_df = metric_df.div(celltype_metrics['fit_steady_s_all'], axis = 0)
    metric_df = metric_df.fillna(fillna)

    plot_df =  metric_df.T
    plot_df = plot_df[sort_genes] if sort_genes is not None else plot_df
    
    if log_norm:
        norm = LogNorm()
    else:
        norm = None

    heatmap = sns.clustermap(
        plot_df,
        col_cluster = sort_genes is None,
        figsize = (10, 2.5),
        z_score = z_score,
        norm = norm
    )
    heatmap.ax_row_dendrogram.set_visible(False) 
    heatmap.ax_col_dendrogram.set_visible(False) 
    plt.title(metric)

def plot_velocities(ad, color = 'Celltype', vkey = "velocity"):
    fig, ax = plt.subplots(1, 3, figsize = (16, 5))
    
    scv.pl.velocity_embedding_stream(
        ad,
        vkey = vkey,
        basis='umap', 
        color = color,
        size = pt_size,
        ax = ax[0],
        show = False
    )
    scv.pl.scatter(
        ad,
        basis = 'umap',
        color = f'{vkey}_confidence',
        cmap = 'coolwarm',
        perc=[5, 95],
        size = pt_size,
        ax = ax[1],
        show = False
    )       
    scv.pl.scatter(
        ad,
        basis = 'umap',
        color = f'{vkey}_length',
        cmap = 'coolwarm',
        perc=[5, 95],
        size = pt_size,
        ax = ax[2],
        show = False
    )

    fig.tight_layout()
    plt.show()

#######################################
 ## scvelo utils
#######################################

def copy_velocity_params(ad, ad_velo, vkey = 'velocity', uns = None):

    if (ad.shape[1] > ad_velo.shape[1]):
        print('filtering to genes with velocity estimates')
        if ad.raw is None:
            print('ad does not conatin raw data, saving full data to ad.raw')
            ad.raw = ad.copy()
        else:
            print('full data in ad.raw')
        ad = ad[:, ad_velo.var_names]

    # add layers
    # f'velocities{vkey}_u'
    layers = ['fit_t', 'fit_tau', 'fit_tau_', vkey]
    for l in layers:
        ad.layers[l] = ad_velo[ad.obs_names, ad.var_names].layers[l].copy()

    # add obs
    def add_obs(obs_names):
        obs_names = [o for o in obs_names if o in ad_velo.obs.columns]
        if len(obs_names) > 0:
            ad.obs[obs_names] = ad_velo.obs[obs_names].values

    scvelo_obs =  [
        f'{vkey}_length',
        f'{vkey}_confidence',
        f'{vkey}_confidence_transition', 
        f'{vkey}_self_transition'
    ]
    add_obs(scvelo_obs)
    ad.obs = ad.obs.infer_objects()
    # ad.obs[scvelo_obs] = ad_velo.obs[scvelo_obs].values
        
    # add vars

    # # TODO this should be velocity_vkey for newer models
    # velovi_vars = [
    #     f'{vkey}_gamma', 
    #     f'{vkey}_qreg_ratio', 
    #     f'{vkey}_r2', 
    #     f'{vkey}_genes', 
    #     f'permutation_score', 
    #     f'{vkey}_gamma',
    #     f'{vkey}_qreg_ratio', 
    #     f'{vkey}_r2', 
    #     f'{vkey}_genes'
    # ]
    def add_vars(var_names):
        var_names = [v for v in var_names if v in ad_velo.var.columns]
        if len(var_names) > 0:
            ad.var[var_names] = ad_velo.var[var_names].values
    add_vars(SCVELO_VARS)
    # add_vars(velovi_vars)
    ad.var = ad.var.infer_objects()

    # add varm
    if 'loss' in ad_velo.varm.keys():
        ad.varm['loss']  = ad_velo[:, ad.var_names].varm['loss']
    
    # add uns
    if uns:
        ad.uns['recover_dynamics'] = uns.copy()
    else:
        ad.uns['recover_dynamics'] = ad_velo.uns['recover_dynamics'].copy()

    return ad

def velocity_graph(ad, vkey = 'velocity', gene_subset = None, n_neighbors = None, xkey = 'generative_scvi'):
    scv.tl.velocity_graph(
        ad,
        vkey = vkey,
        gene_subset = gene_subset,
        sqrt_transform = False,
        compute_uncertainties = True,
        n_neighbors = n_neighbors,
        xkey = xkey,
    )
    scv.tl.velocity_confidence(ad, vkey = vkey)

    return ad

def preprocess_filter_genes(ad, min_obs = 50, min_counts = 20):
    counts_spliced = ad.layers['spliced'].sum(axis = 0)
    counts_unspliced = ad.layers['unspliced'].sum(axis = 0) 
    enough_counts = (counts_spliced >= min_counts) & \
        (counts_unspliced >= min_counts)
    print(f'filtered {ad.shape[1] - enough_counts.sum()} genes due to insufficient counts')
    ad =  ad[:, enough_counts.T].copy()

    if type(ad.layers['spliced']) is sparse.csr_matrix:
        both_measured = (ad.layers['spliced'] != 0).multiply((ad.layers['unspliced'] != 0))
    else:
        both_measured = (ad.layers['spliced'] != 0) * (ad.layers['unspliced'] != 0)
    n_both_measured = both_measured.sum(axis = 0)
    enough_obs = n_both_measured >= min_obs 
    print(f'filtered {(n_both_measured < min_obs).sum()} genes due to insufficient observations')
    ad = ad[:, enough_obs].copy()

    return ad

def preprocess_moments(ad, k = 30, use_rep = 'X_scanvi', layer = 'raw', s_layer = 'spliced', u_layer = 'unspliced'):
    X = ad.X.copy()
    ad.X = ad.layers[layer]
    ad.layers['spliced'] = ad.layers[s_layer].copy()
    ad.layers['unspliced'] = ad.layers[u_layer].copy()

    if 'Ms' in ad.layers:
        del ad.layers['Ms']
        del ad.layers['Mu']

    if k != 0:
        sc.pp.neighbors(ad, n_neighbors = k, use_rep = use_rep, metric = 'cosine')

    scv.pp.moments(ad, n_neighbors = k, use_rep = use_rep)
    ad.X = X

    return ad

def get_scvelo_params(ads_scvelo):
    def read_group_vars(ads, metric, filter = False):
        get_metric = lambda ad: ad.var[metric] 
        scvelo_metric = pd.DataFrame(
            {group:get_metric(ad) for group, ad in ads.items()}
        )
        scvelo_metric.columns = [f'{metric}_{c}'.replace(' ', '_') for c in scvelo_metric.columns]
        return scvelo_metric

    metrics_dict = {m:read_group_vars(ads_scvelo, m) for m in SCVELO_VARS}
    celltype_metrics = pd.concat(metrics_dict.values(), axis = 1)
    # NAs in binary cols cause errors saving replace with false
    binary_cols = celltype_metrics.columns[['pass' in c for c in celltype_metrics.columns]]
    celltype_metrics[binary_cols] = celltype_metrics[binary_cols].fillna(value = False)

    return celltype_metrics

def get_scvelo_metric(
    metric,
    celltype_metrics,
    drop_all = False
):
    cols = [c for c in celltype_metrics.columns if metric in c]
    if drop_all:
        cols = list(set(cols).difference([f'{metric}_all']))

    return celltype_metrics[cols]

def scvelo_normalize_reads(ad):
    s_adjusted = ad.layers["Ms"] - ad.var['fit_s0'].values
    s_adjusted[s_adjusted < 0] = 0
    s_scaled = s_adjusted / ad.var['fit_steady_s'].values

    u_adjusted = ad.layers["Mu"] - ad.var['fit_u0'].values
    u_adjusted[u_adjusted < 0] = 0
    u_scaled = u_adjusted / ad.var['fit_steady_u'].values

    ad.layers["Ms"] = s_scaled
    ad.layers["Mu"] = u_scaled

    return ad

#######################################
 ## fit scvelo dynamical model(s)
 ## parallelize batch jobs with slurm
#######################################

def fit_scvelo(ad, diff = False):
    if type(ad) is str:
        ad = anndata.read_h5ad(ad)

    if not diff:
        scv.tl.recover_dynamics(
            ad,
            var_names = ad.var_names,
            fit_basal_transcription = True,
            fit_scaling = False
        )
        scv.tl.velocity(
            ad,
            mode = "dynamical",
            fit_offset = True,
            fit_offset2 = True,
            fit_scaling = False,
            filter_genes = False,
            min_likelihood = 0,
            min_r2 = - np.inf
        )

    else:
        # for differential kinetics test we are testing if model fit on 
        # subset of data is significantly more likely than model fit on all cells.
        # so in this case we are calulcating the likelihood of the subset of cells
        # against the prediffexialized parameters from the model trained on all cells
        scv.tl.recover_dynamics(
            ad,
            var_names = ad.var_names,
            fit_basal_transcription=True,
            fit_scaling=False,
            load_pars=True,
            max_iter = 1
        )

    return ad

def batch_fit(ad, n_batches, batch_dir, n_gb = 16, diff = False):
    batch_id = np.arange(ad.shape[1]) % n_batches
    ad.var['scvelo_batch'] = batch_id
    if not osp.isdir(batch_dir):
        os.makedirs(batch_dir)

    cmds = []
    jobs = []
    for i in range(n_batches):
        ad_path = osp.join(batch_dir, f'ad_{i}.h5ad')
        ad[:, ad.var.scvelo_batch == i].write_h5ad(ad_path)

        cmd = [
            # "python /group/mouse_vc/analysis/scripts/velocity_analysis.py",
            "python /home/mo/github_projects/vascular_calcification_sc/analysis/pseudotime/scvelo_tools.py",
            f"--path_to_h5ad {ad_path}"
        ]
        if diff:
            cmd += ["--diff"]
        cmd = " ".join(cmd)
        cmds += [cmd]
        job = slurm.Job(
            cmd,
            name=f"scvelo_{i}",
            out_file=osp.join(batch_dir, f"scvelo_{i}.out"),
            err_file=osp.join(batch_dir, f"scvelo_{i}.err"),
            queue="standard",
            cpu=4,
            mem=(n_gb + 1) * 1000,
        )
        jobs += [job]
        
    # if args.use_slurm:
    #     print("Launching slurm jobs")
    slurm.multi_run(jobs, verbose=True)
    # else:
    #     print("Running jobs locally")
    #     for cmd in cmds:
    #         subprocess.run(cmd.split(" "))

    return

def batch_gather(n_batches, batch_dir, verbose = False):
    ad_joined = None
    # ads = []
    for i in tqdm.tqdm(range(n_batches)):
        if verbose:
            print(f'reading batch {i}')
        try:
            ad = anndata.read_h5ad(
                osp.join(batch_dir, f'ad_{i}.h5ad')
            )
            del ad.layers['Ms']
            del ad.layers['Mu']
        except:
            print(f'failed to load file {i} from {batch_dir}')
            continue
    #     ads += [ad]
        if ad_joined is None:
            ad_joined = ad
            ad_joined.uns['recover_dynamics'] = ad.uns['recover_dynamics'].copy()
        else:
            ad_joined = anndata.concat([ad_joined, ad], axis = 1)
      
        del ad
    # ad_joined = anndata.concat(ads, axis = 1)

    return ad_joined

def gather_groupby(n_batches, batch_dir, groups, verbose = False):
    ads = {}
    
    for group in groups:
        if verbose:
            print(f'for {group} model...')
        group_dir = osp.join(batch_dir, group)
        group_dir = group_dir.replace(' ', '_')
        ads[group] = batch_gather(n_batches, group_dir)

    return ads

def fit_groupby_scvelo(
    ad, 
    groupby, 
    n_batches, 
    batch_dir, 
    n_gb = 16
):

    def fit_group(ad_group, group_dir, diff = False):
        batch_fit(
            ad_group,
            n_batches = n_batches, 
            batch_dir = group_dir,
            n_gb = n_gb,
            diff = diff
        )
        print()

    # # fit model for all cells 
    print(f'fitting scvelo model for {GLOBAL_FLAG} dynamics')
    fit_group(ad, osp.join(batch_dir, GLOBAL_FLAG))

    # # fit model for each group (celltype) indidivually
    groups = list(ad.obs[groupby].unique())
    for group in groups:
        print(f'fitting scvelo model for {group} dynamics')
        group_dir = osp.join(batch_dir, group)
        group_dir = group_dir.replace(' ', '_')
        ad_group = ad[ad.obs[groupby] == group].copy()
        fit_group(ad_group, group_dir)
    
    all_groups = groups + [GLOBAL_FLAG]
    ads_scvelo = gather_groupby(
        n_batches,
        batch_dir,
        all_groups,
        verbose = True
    )        

    return ads_scvelo

def filter_likelihoods(celltype_metrics, min_likelihood = 0.10):
    celltype_likelihoods = get_scvelo_metric('fit_likelihood', celltype_metrics)
    max_likelihood = celltype_likelihoods.max(axis = 1)
    pass_likelihood = max_likelihood.index[max_likelihood >= min_likelihood]

    print(f'{len(pass_likelihood)} genes with scvelo signal')
    return list(pass_likelihood), celltype_likelihoods

# def filter_genes_scvelo(ad, show = True):
#     def otsu_threshold(ad, metric):
#         gene_stats = ad.var[[metric]]
#         gene_stats = gene_stats[~pd.isna(gene_stats[metric])]
#         gene_stats['rank'] = rankdata(gene_stats[metric])

#         genes_threshold = threshold_otsu(gene_stats[metric].values)
#         genes_with_signal = ad.var_names[(ad.var[metric] >= genes_threshold)]
#         len(genes_with_signal)

#         if show:
#             fig, ax = plt.subplots(2, 1, figsize = (5, 5))
#             sns.lineplot(
#                 x = metric,
#                 y = 'rank',
#                 data = gene_stats,
#                 ax = ax[0]
#             )
#             ax[0].axvline(x = genes_threshold, ymin = 0, ymax = gene_stats.shape[0], color = 'red')
#             ax[1].hist(gene_stats[metric].values, bins = 100)
#             ax[1].axvline(x = genes_threshold, ymin = 0, ymax = 1, color = 'red')
#             plt.show()

#         return genes_threshold

#     likelihood_threshold = otsu_threshold(ad, 'fit_likelihood')
#     ad.var['scvelo_pass'] = ad.var.fit_likelihood > likelihood_threshold
#     print(f'filtering {ad.shape[1] - ad.var.scvelo_pass.sum()} genes without signal')

#     return ad

#######################################
 ## adapted differential kinetics
#######################################

def differential_lr_test(likelihoods, celltypes, alpha = 0.10):

    def lr_test(likelihood, null_likelihood):
        likelihood_ratio = np.log(likelihood) - np.log(null_likelihood)
        # TODO: I think theres 6dfs for the 6 infered params in the scvelo model
        p = 1 - stats.chi2.cdf(2 * likelihood_ratio, 6)
        p[np.isnan(p)] = 1
        _, q, _, _ = multipletests(p, alpha = alpha, method="fdr_bh")

        return p
    
    def plot_test(all_likelihoods):
        fig, ax = plt.subplots(1, len(celltypes), figsize = (5*len(celltypes), 5))
        for i, celltype in enumerate(celltypes):
            celltype = celltype.replace(' ', '_')
            sns.scatterplot(
                x = f'null_likelihood_{celltype}',
                y = f'fit_likelihood_{celltype}',
                hue = f'lr_test_{celltype}',
                data = all_likelihoods,
                linewidth = 0,
                legend = False,
                ax = ax[i]
            )
            ax[i].set_title(celltype)
            ax[i].set_xlabel('non-specific likelihood')
            ax[i].set_ylabel('celltype-specific likelihood')

        plt.show()

    for i, celltype in enumerate(celltypes):
        celltype = celltype.replace(' ', '_')
        likelihoods[f'lr_test_{celltype}'] = lr_test(
            likelihoods[f'fit_likelihood_{celltype}'],
            likelihoods[f'null_likelihood_{celltype}']
        )

    plot_test(likelihoods)

    lr_test_signficance = likelihoods[[f'lr_test_{celltype.replace(" ", "_")}' for celltype in celltypes]]
    lr_test_signficance = lr_test_signficance.rename(
        columns = {c:c.replace('lr_test_', '') for c in lr_test_signficance.columns}
    )
    diff_genes = lr_test_signficance.apply(lambda x: list(x.index[x <= alpha]))

    return diff_genes, lr_test_signficance

def differential_kinetics(
        # ad,
        # ads_scvelo,
        # groupby,
        celltype_likelihoods,
        n_batches,
        batch_dir,
        alpha = 0.10
): 
    def fit_group(ad_group, group_dir, diff = False):
        batch_fit(
            ad_group,
            n_batches = n_batches, 
            batch_dir = group_dir,
            n_gb = 8,
            diff = diff
        )
        print()

    # celltypes = list(ad.obs['Celltype'].unique())
    # The null hypothesis is no differential kinetics, in that case
    # a model fit on a specific celltype/subtype will not be significantly
    # more likely than a model fit on all data

    # 1. to generate the null we will subset to cells in relevant celltype
    # and then use model params from model fit on all data to assess likelihood
    diff_dir = osp.join(batch_dir, 'diff')
    if not osp.isdir(diff_dir):
        os.mkdir(diff_dir)

    # ad_global = ads_scvelo[GLOBAL_FLAG].copy()
    # ad_global.obs[groupby] = ad[ad_global.obs_names].obs[groupby]
    # groups = list(ad_global.obs[groupby].unique())
    groups = ['Fibrochondrocyte', 'Fibroblast', 'Smooth muscle cell']

    # for group in groups:
    #     # test subset of data against pre-initialized scvelo model
    #     ad_diff = ad_global[ad_global.obs[groupby] == group].copy()
    #     group_dir = osp.join(diff_dir, group.replace(' ', '_'))
    #     fit_group(ad_diff, group_dir, diff = True)

    ads_null = gather_groupby(n_batches, diff_dir, groups)
    null_params = get_scvelo_params(ads_null)
    null_likelihoods = get_scvelo_metric(
        'fit_likelihood',
        null_params,
        drop_all = True
    )
    null_likelihoods = null_likelihoods.rename(
        columns = {
            c: c.replace('fit', 'null')
            for c in null_likelihoods.columns
        }
    )
    all_likelihoods = celltype_likelihoods.merge(
        null_likelihoods,
        how = 'left',
        left_index = True,
        right_index = True
    )

    # 3. Test for differential kinetics as identified using celltype specific model and null
    differntial_genes, differntial_qs =  differential_lr_test(
        all_likelihoods, 
        groups,
        alpha = alpha
    )

    print('found following number of genes with celltype specific kinetics')
    print(differntial_genes.apply(len))

    return differntial_genes, differntial_qs


#######################################
 ## scvelo simulation
#######################################

def unspliced(tau, u0, alpha, beta):
    expu = np.exp(-beta * tau)
    return u0 * expu + alpha / beta * (1 - expu)

def spliced(tau, s0, u0, alpha, beta, gamma):
    c = (alpha - u0 * beta) * invert(gamma - beta)
    expu, exps = np.exp(-beta * tau), np.exp(-gamma * tau)
    return s0 * exps + alpha / gamma * (1 - exps) + c * (exps - expu)
    
def vectorize(t, t_, alpha, beta, gamma=None, alpha_=0, u0=0, s0=0, sorted=False):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        o = np.array(t < t_, dtype=int)
    tau = t * o + (t - t_) * (1 - o)

    u0_ = unspliced(t_, u0, alpha, beta)
    s0_ = spliced(t_, s0, u0, alpha, beta, gamma if gamma is not None else beta / 2)

    # vectorize u0, s0 and alpha
    u0 = u0 * o + u0_ * (1 - o)
    s0 = s0 * o + s0_ * (1 - o)
    alpha = alpha * o + alpha_ * (1 - o)

    if sorted:
        idx = np.argsort(t)
        tau, alpha, u0, s0 = tau[idx], alpha[idx], u0[idx], s0[idx]
    return tau, alpha, u0, s0
    
def simulate_dynamics(tau, alpha, beta, gamma, u0, s0, scaling, u_std, s_std):

    ut, st = SplicingDynamics(
        alpha = alpha, 
        beta = beta,
        gamma = gamma,
        initial_state = [u0, s0]
    ).get_solution(tau, stacked=False)
    
    # if noise_model == "normal":  # add noise
    ut += np.random.normal(scale = 1 * np.percentile(ut, 99) / 10, size = len(ut))
    st += np.random.normal(scale = 1 * np.percentile(st, 99) / 10, size = len(st))
    # ut += np.random.normal(scale = u_std, size = len(ut))
    # st += np.random.normal(scale = s_std, size = len(st))
    # ut, st = np.clip(ut, 0, None), np.clip(st, 0, None)
    # ut /= scaling
    # st /= scaling

    # ut /= max(ut)
    # ut *= steady_u
    # st /= max(st)
    # st *= steady_s
    
    return ut, st

def cycle(array, n_vars=None):
    if isinstance(array, (np.ndarray, list, tuple)):
        return (
            array if n_vars is None else array * int(np.ceil(n_vars / len(array)))
        )
    else:
        return [array] if n_vars is None else [array] * n_vars

def simulate_phase_diagram(ad):
    n_obs, n_vars = ad.shape

    scvelo_params = ad.var[SCVELO_VARS]
    t = ad.layers['fit_t']
    switches = scvelo_params['fit_t_'].values 
    
    U = np.zeros(shape=(n_obs, n_vars))
    S = np.zeros(shape=(n_obs, n_vars))
    
    for i in tqdm.tqdm(range(n_vars)):
        params = scvelo_params.iloc[i][SCVELO_VARS]

        # alpha_i, beta_i, gamma_i, switch_i, scaling_i, std_u, std_s, steady_u, steady_s = ['fit_alpha', 'fit_beta', 'fit_gamma', 'fit_t_', 'fit_scaling', 'fit_std_u', 'fit_std_s', 'fit_steady_u', 'fit_steady_s',]

        alpha_i = params[0] 
        beta_i = params[1]
        gamma_i = params[2]
        switch_i = params[3]
        scaling_i = params[4]
        std_u = params[5]
        std_s = params[6]
        u0_i = params[8]
        s0_i = params[9]

        pval = params[10]
        likelihood = params[7]
        steady_u = params[11]
        steady_s = params[12]
        variance = params[13]
        alignment_scaling = params[14]
        r2 = params[15]

        switch_i = np.array([switch_i] * n_obs)
        t_i = t[:, i]

        # alpha_i /= scaling_i
        # beta_i /= scaling_i
        # gamma_i /= scaling_i
        # t_i *= scaling_i
        # switch_i *= scaling_i
        
        tau, alpha_vec, u0_vec, s0_vec = vectorize(
            t_i,
            switch_i,
            alpha_i, 
            beta_i, 
            gamma_i, 
            alpha_=0, 
            u0=u0_i, 
            s0=s0_i
        )
        
        U[:, i], S[:, i] = simulate_dynamics(
            tau,
            alpha_vec,
            beta_i,
            gamma_i,
            u0_vec,
            s0_vec,
            scaling_i,
            std_u,
            std_s
        )

    return U, S

##########################
##########################

def make_parser():
    parser = configargparse.ArgParser(
        description="Fit CellBender models to identify cell barcodes and remove background noise."
    )
    parser.add_argument(
        "--diff",
        action="store_true",
        default=False,
        help='for differential kinetics test.',
    )
    parser.add_argument(
        "--path_to_h5ad",
        type=str,
        help="path to the output, concatenated h5ad file."
    )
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

    ad = fit_scvelo(args.path_to_h5ad, diff = args.diff)
    ad.write_h5ad(args.path_to_h5ad)

if __name__ == "__main__":
    main()

