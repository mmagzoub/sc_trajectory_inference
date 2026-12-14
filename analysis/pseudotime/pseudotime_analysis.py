
import os.path as osp
import pandas as pd
import numpy as np

import anndata
import scanpy as sc
import scvelo as scv
import cellrank as cr
from cellrank.kernels import ConnectivityKernel
from cellrank.kernels import VelocityKernel
from moscot.problems.time import TemporalProblem
from cellrank.kernels import RealTimeKernel
from cellrank.estimators import GPCCA, CFLARE

from scipy.sparse import csr_matrix, issparse, save_npz, load_npz


from skimage.filters import threshold_otsu
from scipy.stats import rankdata
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests


import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


import tqdm

import math

import multiprocessing

from matplotlib.colors import SymLogNorm, LogNorm, Normalize


import warnings
warnings.simplefilter("ignore", UserWarning)

import itertools

pt_size = 30

import sys
sys.path += ['/group/mouse_vc/analysis/scripts']

import velocity_analysis as velocity
import my_plots

#######################################
 ## Plotting Utilities
#######################################

def plot_cellrank_estimator(estimator, ax):

    eigenvals = estimator.eigendecomposition['D'].astype(np.float16)
    n_components = len(eigenvals)
    plot_component = np.arange(n_components) + 1
    # plot eigendecomposition
    ax[1].scatter(
        plot_component,
        eigenvals
    )
    ax[1].set_xticks(ticks = plot_component, labels = plot_component)
    ax[1].set_title(f'real component of the top {n_components}\neigenvalues')
    plt.show()

def plot_coarse_transition_matrix(coarse_transition_matrix, ax = None, fontsize = 6):

        matrix_diagonal = np.diagonal(coarse_transition_matrix)
        matrix_diagonal = pd.Series(matrix_diagonal, index = range(len(matrix_diagonal)))
        color_threshold = matrix_diagonal.min()

        matrix_diagonal = matrix_diagonal.sort_values(ascending = True)
        coarse_transition_matrix = coarse_transition_matrix.iloc[
            list(matrix_diagonal.index),
            list(matrix_diagonal.index)
        ]
        coarse_transition_matrix.index = [f'{i}_out' for i in coarse_transition_matrix.index]
        coarse_transition_matrix.columns = [f'{i}_in' for i in coarse_transition_matrix.columns]
        coarse_transition_matrix[coarse_transition_matrix < 0] = 0

        if ax is None:
            fig, ax = plt.subplots(1,1, figsize = (7.5, 7.5))
        
        # sns.clustermap(
        sns.heatmap(
            5 * np.log1p(coarse_transition_matrix),
            norm = SymLogNorm(vmax=np.log1p(color_threshold), linthresh=1e3),
            annot = coarse_transition_matrix,
            cmap = 'viridis',
            fmt = ".2f",
            annot_kws={'fontsize': fontsize},
            cbar = False,
            ax = ax,
        )
        ax.set_yticks(labels = ax.get_yticklabels(), ticks = ax.get_yticks(), rotation = 0)
        ax.set_xticks(labels = ax.get_xticklabels(), ticks = ax.get_xticks(),rotation = 45)
        ax.tick_params(axis='x', labelsize=fontsize)
        ax.tick_params(axis='y', labelsize=fontsize)

#######################################
 ## Infer States
#######################################

def infer_states(ad, estimator, n_states, n_cells, show_memberships = True):
    # estimator.compute_macrostates(n_states = n_states, n_cells = n_cells)
    estimator.fit(n_states = n_states, n_cells = n_cells)

    estimator.predict_initial_states()
    predicted_inital = estimator.initial_states.cat.categories.tolist()
    print(f'predicted inital states: {", ".join(predicted_inital)}')
    try:
        estimator.predict_terminal_states(stability_threshold = 0.75)
        predicted_terminal = estimator.terminal_states.cat.categories.tolist()
        print(f'predicted terminal states: {", ".join(predicted_terminal)}')
    except:
        print(f'no terminal states predicted')

    # fig, ax = plt.subplots(1, 2, figsize = (7.5, 5))
    fig, ax = plt.subplots(2, 2, figsize = (10, 10))
    estimator.plot_coarse_T(order='stability')
    plt.close()
    estimator.plot_macrostates('all', size = 10, basis = 'X_umap', ax = ax[0, 0], show = False)

    coarse_transition_matrix = pd.DataFrame(estimator.coarse_T)
    plot_coarse_transition_matrix(coarse_transition_matrix, ax = ax[0, 1])

    def plot_bars(x, ax, title):
        ax.bar(
            x = x.index,
            height = x
        )
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        ax.set_title(title)
        ax.set_xlabel('state')
        ax.set_ylabel('proportion')

    matrix_diagonal = 1 - np.diagonal(coarse_transition_matrix)
    proportion_transition = pd.Series(matrix_diagonal, index = range(len(matrix_diagonal)))
    plot_bars(proportion_transition, ax[1, 0], 'initial:\t\nproportion transitioning')

    proportion_stationary = estimator.coarse_stationary_distribution
    plot_bars(proportion_stationary, ax[1, 1], 'terminal:\t\nproportion stationary')

    state_membership = pd.DataFrame(estimator.macrostates_memberships)
    state_membership.columns = [f'macrostate_{s}' for s in state_membership.columns]
    state_membership.index = ad.obs_names
    ad.obs[state_membership.columns] = state_membership
    
    if show_memberships:
        sc.pl.umap(
            ad, 
            color = state_membership.columns,
            size = pt_size,
            ncols = n_states,
            cmap = 'Spectral_r'
        )

    return ad, estimator, coarse_transition_matrix

def top_transitions(coarse_matrix):
    transitions_df = coarse_matrix.reset_index().melt(
        id_vars = ['index'], 
        var_name = 'state_in', 
        value_name = 'probability'
    )
    transitions_df = transitions_df.rename(columns={'index': 'state_out'})
    # remove self transitions
    transitions_df = transitions_df[transitions_df.state_out != transitions_df.state_in]
    transitions_df = transitions_df.sort_values('probability', ascending = False)
    print(
        transitions_df[transitions_df.probability > 0.05]
    )

    return transitions_df

#######################################
 ## Combine Velocity Programs
#######################################

def read_program_metric(ad, metric, n_components, axis = 0):
    # TODO: rerun code without typo
    # if metric == "length_velocity":
    #     metric_df = ad.obs[[f'{metric}_NFM{i}' for i in range(1, n_components)]].copy()
    #     metric_df.columns =  [c.replace(f"{metric}_NFM", "NMF") for c in metric_df.columns]
    # else:
    if axis == 0:
        # metric_df = ad.obs[[f'{metric}_NMF{i}' for i in range(1, n_components)]].copy()
        metric_df = ad.obs[[f'{metric}_NMF{i}' for i in range(n_components)]].copy()
    else:
        # metric_df = ad.var[[f'{metric}_NMF{i}' for i in range(1, n_components)]].copy()
        metric_df = ad.var[[f'{metric}_NMF{i}' for i in range(n_components)]].copy()

    metric_df.columns =  [c.replace(f"{metric}_", "") for c in metric_df.columns]
    
    return metric_df

def program_stats(ad, n_components, show = True):
    program_lengths = read_program_metric(ad, 'length_velocity', n_components)
    program_weights = read_program_metric(ad, 'coefficient', n_components)
    program_genes = read_program_metric(ad, 'geneset', n_components, axis = 1)
    program_n_genes = program_genes.sum(axis = 0)

    norm_lengths = program_lengths.sum(axis = 0) / program_n_genes
    proportion_total_velocity =  norm_lengths / norm_lengths.sum()

    program_total_weight = program_weights.sum(axis = 0)
    proportion_total_weights = program_total_weight / program_total_weight.sum()
   
    proportion_total_importance = proportion_total_velocity * proportion_total_weights
    proportion_total_importance /= proportion_total_importance.sum()

    if show:
        fig, ax = plt.subplots(1, 3, figsize = (10, 3), sharey = True)
        def plot_proportions(proportions, ax, title):
            ax.bar(x = proportions.index, height = proportions)
            ax.set_xticks(ticks = ax.get_xticks(), labels = ax.get_xticklabels(), rotation = 90)
            ax.set_yticks(ticks = ax.get_yticks(), labels = ax.get_yticklabels())
            ax.set_title(f'Proportion of total\n{title}')
            ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))

        plot_proportions(proportion_total_weights, ax[0], 'cell "mass"')
        plot_proportions(proportion_total_velocity, ax[1], 'velocity "flux"')
        plot_proportions(proportion_total_importance, ax[2], '"importance"')
        plt.show()

    out = pd.DataFrame(
        {
            'weight' : proportion_total_weights,
            'velocity' : proportion_total_velocity,
            'importance' : proportion_total_importance
        }
    )
    
    return out

# def make_program_kernel(ad_path, programs_dir, program):
#     ad_program = anndata.read_h5ad(
#         osp.join(programs_dir, f'ad_{program}.h5ad')
#     )

#     velocity_kernel = VelocityKernel(
#         ad_program, 
#         vkey = f'velocity_{program}',
#         xkey = 'generative_scvi'
#     )
#     velocity_kernel.compute_transition_matrix(
#         similarity = 'cosine',
#         model = "monte_carlo",
#         n_samples = 100,
#         n_jobs = 10
#     )
#     transition_probs = velocity_kernel.transition_matrix.copy()
#     save_npz(
#         osp.join(programs_dir, f"transition_matrix_{program}.npz"),
#         transition_probs
#     )

#     fig, ax = plt.subplots(1, 2, figsize = (10, 5), sharex = False, sharey = False)
#     plot_program_stream(
#         # only plot cells where program usage is greater than 10%
#         ad_program[ad_program.obs[f'coefficient_{program}'] >= 0.10],
#         velocity_kernel,
#         program,
#         ax[0],
#         ax[1],
#     )
#     fig.savefig(
#         osp.join(programs_dir, f'streams_{program}.png')
#     ) 

# def make_program_kernel(ad, n_programs, programs_dir, n_gb = 16):
#     jobs = []

#     for i in range(n_programs):
#         program = f"NMF{i}"
#         print(program)
        
#         # apply shrinkage to gene expression so
#         # cosine distance magnitudes will place more emphasis on important genes
#         # for that program
#         program_genes = ad.var_names[ad.var[f'geneset_{program}']]
#         ad_program = ad[:, program_genes].copy()
#         velocity_program = ad_program.var[f'program_{program}']
#         program_scores = abs(velocity_program)
#         program_scores *= len(program_genes) / program_scores.sum()
#         ad_program.layers['generative_scvi'] = ad_program.layers['generative_scvi'] * program_scores.values
#         ad_program.write_h5ad(
#             osp.join(programs_dir, f'ad_{program}.h5ad')
#         )
#         del ad_program

#         cmd = [
#             "python /home/mo/github_projects/vascular_calcification_sc/analysis/pseudotime/pseudotime_anlaysis.py",
#             f"--programs_dir {programs_dir}",
#             f"--program {program}"
#         ]
#         cmd = " ".join(cmd)
#         job = slurm.Job(
#             cmd,
#             name=f"vk_{program}",
#             out_file=osp.join(programs_dir, f"vk_{program}.out"),
#             err_file=osp.join(programs_dir, f"vk_{program}.err"),
#             queue="standard",
#             cpu=4,
#             mem=(n_gb + 1) * 1000,
#         )
#         jobs += [job]
        
#     slurm.multi_run(jobs, verbose=True)

def make_velocity_kernels(ad, n_programs, plot = True):
    velocity_matrices = {}

    if plot:
        fig, ax = plt.subplots( 
            2,
            n_programs, 
            figsize = (5 * n_programs, 10), 
            sharex = False,
            sharey = False
        )
        fig.tight_layout()

    for i in range(n_programs):
        program = f"NMF{i}"
        print(program)
        
        # apply shrinkage to gene expression so
        # cosine distance magnitudes will place more emphasis on important genes
        # for that program
        program_genes = ad.var_names[ad.var[f'geneset_{program}']]
        ad_program = ad[:, program_genes].copy()
        velocity_program = ad_program.var[f'program_{program}']
        program_scores = abs(velocity_program)
        program_scores *= len(program_genes) / program_scores.sum()
        # I accidentally log transformed earlier
        ad_program.layers['generative_scvi'] = np.expm1(ad_program.layers['generative_scvi'])
        ad_program.layers['generative_scvi'] = ad_program.layers['generative_scvi'] * program_scores.values

        velocity_kernel = VelocityKernel(
            ad_program, 
            vkey = f'velocity_{program}',
            xkey = 'generative_scvi',
            graph_key = 'connectivities'
        )
        velocity_kernel.compute_transition_matrix(
            similarity = 'cosine',
            model = "monte_carlo",
            n_samples = 100,
            n_jobs = 10
        )
        velocity_matrices[program] = velocity_kernel.transition_matrix.copy()
        if plot:
            plot_program_stream(
                ad_program,
                # only plot cells where program usage is greater than 10%
                # ad_program[ad_program.obs[f'coefficient_{program}'] >= 0.10],
                velocity_kernel,
                program,
                ax[0, i],
                ax[1, i],
            )
    
        del ad_program
        del velocity_kernel
            
    return velocity_matrices

def add_velocity_kernels(
    ad,
    velocity_matrices,
    n_programs,
    n_components,
    color = 'velocity_celltype'
    ):
    program_weights = read_program_metric(ad, 'coefficient', n_programs)

    # create consensus transition matrix by adding the
    # program specific velocity graphs
    connectivities_graph = ad.obsp['connectivities']
    edge_idxs = (connectivities_graph != 0).nonzero()
    consensus_matrix = csr_matrix(connectivities_graph.shape)

    print('creating consensus graph:')
    for program, program_transition_matrix in velocity_matrices.items():
        print(f"adding {program}'s transition probs...")
        weight_matrix = csr_matrix(program_transition_matrix.shape)
        # program usage for each cell
        cell_weights = program_weights[program].values
        # for each edge, the weight is the average usage score among the two cells
        edge_weigths = (cell_weights[edge_idxs[0]] + cell_weights[edge_idxs[1]]) / 2
        weight_matrix[edge_idxs[0], edge_idxs[1]] = edge_weigths
        weighted_transition_matrix = program_transition_matrix.multiply(weight_matrix)
        # log transform weighted probabilities to avoid underflow
        consensus_matrix += np.log1p(weighted_transition_matrix)

    # untransform 
    consensus_matrix = np.expm1(consensus_matrix)
    # scale weighted probabilities so each cells transition probs sum to 1
    consensus_matrix = consensus_matrix / consensus_matrix.sum(axis = 1)

    # create consensus cellrank model
    kernel = VelocityKernel(ad)
    kernel.transition_matrix = consensus_matrix

    fig, ax = plt.subplots(1, 2, figsize = (12, 5))
    kernel.plot_projection(
        recompute = True,
        color = 'Celltype',
        basis = 'X_umap',
        legend_loc = "none",
        ax = ax[0],
        show = False
    )

    estimator = GPCCA(kernel)
    estimator.compute_schur(n_components=n_components)
    plot_cellrank_estimator(estimator, ax)

    return kernel, estimator

# def add_velocity_kernels(ad, velocity_matrices, n_components, color = 'velocity_celltype'):
#     def grid_multiply(x, y):
#         return x * y

#     def grid_add(x, y):
#         return x + y

#     def grid_apply(coef, grid_fn):
#         X, Y = np.meshgrid(coef, coef)
#         coef_grid = grid_fn(X, Y) 
#         return coef_grid

#     def add_transition_matrices(velocity_matrices):
#         n_programs = len(velocity_matrices)
#         program_weights = read_program_metric(ad, 'coefficient', n_programs)
#         # velocity_lengths = read_program_metric(ad, 'length_velocity', n_programs)
#         # velocity_lengths = velocity_lengths.div(velocity_lengths.sum(axis = 1), axis = 0)
#         # velocity_lengths *= n_programs
#         # program_weights = velocity_weights * velocity_lengths

#         # add transition probabilities from each program 
#         # 
#         # weight transition probability by 'relative' program weight for both cells involved
#         # since the velocity fluxes are absolute this is just ecouranging placing more probability
#         # where program genes are changing
#         # fig, ax = plt.subplots(
#         #     n_programs, 1, 
#         #     figsize = (7.5, 2.5*n_programs), 
#         #     sharex = True
#         # )
#         transition_matrix = csr_matrix((ad.shape[0], ad.shape[0]))
#         for program, program_matrix in velocity_matrices.items(): 
#             transition_weights = grid_apply(program_weights[program] * 0.5, grid_add)    
#             # transition_probs = velocity_kernels[program].transition_matrix.copy()
#             # cnmf_weights = grid_apply(velocity_weights[f'NMF{program}'] * 0.5, grid_add)
#             # ax[program].hist(cnmf_weights.flatten(), bins = 100)
#             # ax[program].hist(transition_weights.flatten(), bins = 100)
#             # ax[program].set_ylabel(program)

#             program_transitions = program_matrix.multiply(transition_weights)
#             transition_matrix += np.log1p(program_transitions)

#         transition_matrix = np.expm1(transition_matrix)
#         transition_matrix = transition_matrix / transition_matrix.sum(axis = 1)
#         # plt.show()

#         return transition_matrix

#     kernel = VelocityKernel(ad)
#     consensus_transitions = add_transition_matrices(velocity_matrices)
#     kernel.transition_matrix = consensus_transitions

#     fig, ax = plt.subplots(1, 2, figsize = (12, 5))
#     kernel.plot_projection(
#         recompute = True,
#         color = color, 
#         basis = 'X_umap',
#         legend_loc = "none",
#         ax = ax[0],
#         show = False
#     )

#     estimator = GPCCA(kernel)
#     estimator.compute_schur(n_components=n_components)
#     plot_cellrank_estimator(estimator, ax)

#     return kernel, estimator

#######################################
 ## Timecourse Optimal Transport Problem
#######################################

def timecourse_estimator(ad, connectivities_kernel, k = 30, n_components = 20, use_rep = 'X_scvi', color = 'celltype_label'):
    tp = TemporalProblem(ad)
    tp = tp.prepare(
        policy = 'sequential', # try tril (e.g. timepoint 4 can be more like timepoint 0 if effect is transient)
        time_key = "moscot_numeric", 
        joint_attr = use_rep
    )
    tp = tp.solve(tau_a = 1, tau_b = 0.8, epsilon = 0.01)

    if 'iroot' in ad.uns.keys():
        del ad.uns['iroot']

    realtime_kernel = RealTimeKernel.from_moscot(tp, use_rep = use_rep, graph_key = 'scvi_connectivities')
    # TODO try out wot from cellrank2
    # realtime_kernel = RealTimeKernel.from_wot(tp, use_rep = use_rep, time_key = 'moscot_numeric')
    realtime_kernel.compute_transition_matrix(
        self_transitions = 'connectivities', 
        conn_kwargs = {'use_rep': use_rep, 'n_neighbors' : k}
    )

    estimator = GPCCA(realtime_kernel)
    estimator.compute_schur(n_components = n_components)
    # realtime_estimator.plot_spectrum(real_only = True, show_eigengap = True)

    # restrict transitions from optimal tansport to 
    # edges in knn graph, add 10% of connectivities kernel
    # so won't have any cell without neighbors
    neighbor_edges = ad.obsp['connectivities'].nonzero()
    realtime_transitions = realtime_kernel.transition_matrix.copy()
    realtime_neighbors = csr_matrix(realtime_transitions.shape)
    realtime_neighbors[neighbor_edges] = realtime_transitions[neighbor_edges]
    realtime_neighbors = realtime_neighbors * 0.90 + connectivities_kernel.transition_matrix * 0.10
    realtime_neighbors /= realtime_neighbors.sum(axis = 0)
    realtime_kernel.transition_matrix = realtime_neighbors

    fig, ax = plt.subplots(1, 2, figsize = (12, 5))
    realtime_kernel.plot_projection(
        recompute = True, 
        color = color, 
        connectivities = ad.obsp['connectivities'],
        basis = 'umap',
        show = False,
        legend_loc = 'none',
        ax = ax[0],
        )

    plot_cellrank_estimator(estimator, ax)

    return realtime_kernel, estimator

#######################################
 ## Plot Kernels
#######################################

def plot_program_stream(ad, program_kernel, program, ax_0, ax_1, linewidth = 2):    
    my_plots.umap_smooth_raster(
        ad,
        color = f'coefficient_{program}',
        method = np.mean,
        ax = ax_0,
        title = f'Velocity program {program}',
        cmap = 'Reds'
    )
    ax_0.set_xlim(ax_0.get_xlim()[::-1])
    ax_0.set_aspect('equal')
    program_kernel.plot_projection(
        recompute = True, 
        color = f'coefficient_{program}',
        basis = 'X_umap',
        legend_loc = "right",
        cmap = 'Reds',
        ax = ax_1,
        norm = Normalize(),
        linewidth = linewidth,
        show = False,
        size = 50,
        alpha = 0.8,
        title = ""
    )
    ax_1.set_aspect('equal')


def plot_timecourse_streams(ad, realtime_kernel, linewidth = 2):
    timepoints = ad.obs.moscot_numeric.cat.categories

    # run so we generate the streams with all data, then subset to timepoint
    # for panels
    realtime_kernel.plot_projection(
        recompute = True,
        connectivities = ad.obsp['connectivities'],
        basis = 'umap',
        show = False
    )
    plt.close()

    fig, ax = plt.subplots(2, len(timepoints), figsize = (5 * len(timepoints), 10), sharex = False, sharey = False)
    for i, t in enumerate(timepoints):
        plot_cells =  ad.obs_names[ad.obs.moscot_numeric == t]

        # TODO add border
        # for spine in ['top', 'right', 'bottom', 'left']:
        #     ax[0, i].spines[spine].set_edgecolor('black')  # Set border color
        #     ax[0, i].spines[spine].set_linewidth(2)     # Set border width

        my_plots.umap_smooth_raster(
            ad,
            cell_subset = plot_cells,
            ax = ax[0, i],
            title = f'T{t} in Timecourse',
            cmap = 'Reds'
        )
        ax[0, i].set_xlim(ax[0, i].get_xlim()[::-1])

        umap_grid, umap_points = my_plots.umap_to_grid(
            ad,
            cell_subset = ad.obs_names[ad.obs.moscot_numeric == t], 
        )

        ad.obs['plot_color'] = umap_points[ad.obs_names]
        scv.pl.velocity_embedding_stream(
            ad[ad.obs.moscot_numeric == t],
            cmap = 'Reds',
            color = 'plot_color',
            norm = Normalize(),
            vkey = 'T_fwd',
            ax = ax[1, i],
            title = '',
            size = 100,
            show = False,
            linewidth = linewidth,
        )
    

        # my_plots.umap_smooth_points(
        #     ad,
        #     cell_subset = plot_cells,
        #     ax = ax[1, i],
        #     title = f'T{t} in Timecourse',
        #     cmap = 'Reds',
        #     pt_size = 100
        # )

    fig.tight_layout()
    plt.show()


#######################################
 ## Define Trajectories
#######################################

def get_state_markers(estimator, n_states, n_cells):
    tmp_estimator = estimator.copy()
    tmp_estimator.set_initial_states(
        states = [str(i) for i in range(n_states)],
        n_cells = n_cells,
        allow_overlap = True
    )
    tmp_estimator.set_terminal_states(
        states = [str(i) for i in range(n_states)],
        n_cells = n_cells,
        allow_overlap = True
    )
    tmp_estimator.compute_fate_probabilities()
    state_markers = tmp_estimator.compute_lineage_drivers(use_raw = True)

    markers_df = []
    for state in tmp_estimator.terminal_states.cat.categories:
        state_stats = state_markers[[f'{state}_corr', f'{state}_qval']]
        state_stats = state_stats.rename(columns = {f'{state}_corr' : 'corr', f'{state}_qval' : 'qval'})
        state_stats['abs_corr'] = np.abs(state_stats['corr'])
        state_stats = state_stats.reset_index()
        state_stats['cell_state'] = state
        markers_df += [state_stats]
    markers_df = pd.concat(markers_df) 
    markers_df = markers_df.sort_values(['cell_state', 'corr'], ascending = False)

    return markers_df

# def correlated_markers(estimator, alpha = 0.05, min_corr = 0.10):
def correlated_markers(estimator):
    lineage_df = estimator.compute_lineage_drivers(use_raw = True)
    sanitize_columns = lambda x: x.split('_')[0]
    lineages = list(set([sanitize_columns(c) for c in lineage_df.columns]))
    initial_states = estimator.initial_states.cat.categories.tolist()
    lineages = list(set(lineages).difference(initial_states))
    lineages.sort()

    lineage_drivers = {}
    for l in lineages:
        # sig = lineage_df[f'{l}_qval'] < alpha
        # corr = lineage_df[f'{l}_corr'] >= min_corr
        # lineage_stats = lineage_df.loc[sig & corr][[f'{l}_corr', f'{l}_qval']]
        lineage_stats = lineage_df[[f'{l}_corr', f'{l}_qval']]
        lineage_stats = lineage_stats.rename(columns = {f'{l}_corr' : 'corr', f'{l}_qval' : 'qval'})
        lineage_stats['abs_corr'] = np.abs(lineage_stats['corr'])
        lineage_stats = lineage_stats.sort_values('abs_corr', ascending = False)
        lineage_drivers[l] = lineage_stats

    def format_stats(corr_stats):
        stats_list = []
        for end_state, stats in corr_stats.items():
            stats_df = pd.DataFrame(stats)
            stats_df['terminal_state'] = end_state
            stats_list += [stats_df]

        return pd.concat(stats_list, axis = 0)
    
    lineage_drivers = format_stats(lineage_drivers)
    lineage_drivers = lineage_drivers.reset_index(names = 'gene')

    return lineage_drivers

def set_transitions(
        ad, 
        estimator, 
        trajectories, 
        state_labels = None, 
        n_reps = 10, 
        member_cutoff = 0.10, 
        auto_adjust = 2.5
    ):

    trajectory_labels = [f'{state_labels[t[0]]} -> {state_labels[t[1]]}' for t in trajectories]
    trajectories = pd.DataFrame(
        trajectories, 
        columns = ['from', 'to']
    )
    trajectories.index = trajectory_labels
    ad.uns['trajectories'] = {
        'state_labels': state_labels,
        'transitions': trajectories
    }

    cells = ad.obs_names
    trajectories = ad.uns['trajectories']['transitions']
    initial_states = set(trajectories['from'])
    initial_states = list(initial_states)
    terminal_states = set(trajectories['to'])
    terminal_states = list(terminal_states)

    estimator.set_initial_states(
        states=initial_states,
        n_cells = n_reps,
        allow_overlap=True
    )
    estimator.set_terminal_states(
        states=terminal_states,
        n_cells = n_reps,
        allow_overlap=True
    )
    estimator.compute_fate_probabilities()
    # these stats will be used to weight pseudotime diffex regression
    fate_probs = estimator.fate_probabilities
    fate_probs = pd.DataFrame(fate_probs.X, columns = fate_probs.names)
    ad.uns['fate_probability'] = fate_probs
    ad.uns['fate_correlation'] = correlated_markers(estimator)

    def get_top(df, n):
        top_cells = {}
        for col in df.columns:
            sorted_df = df.sort_values(by = col, ascending = False)
            top_index = sorted_df.iloc[:n].index.tolist()
            top_cells[col] = cells[top_index]

        return top_cells

    make_df = lambda x: pd.DataFrame(x.X, columns = x.names)
    state_memberships = pd.concat(
        [ 
            make_df(estimator.terminal_states_memberships),
            make_df(estimator.initial_states_memberships)
        ],
        axis = 1
    )
    # in case overlapping terminal and initial states
    state_memberships = state_memberships.loc[
        :,
        ~state_memberships.columns.duplicated()
    ].copy()
    representatives = get_top(state_memberships, n_reps)

    state_memberships = state_memberships - state_memberships.mean(axis = 0)
    state_memberships = state_memberships.apply(var_scale_dpt, axis = 0)
    def z_to_p(z_score):
        # p_value = norm.sf(abs(z_score))  
        p_value = norm.sf(z_score)
        return p_value
    def p_to_q(p_values):
        _, q_values, _, _ = multipletests(p_values, method='fdr_bh')  
        return q_values
    state_pval = state_memberships.apply(z_to_p, axis = 0)
    binary_memberships = state_pval < member_cutoff
    # state_pval = state_pval.apply(p_to_q, axis = 0)
    # flattened_pval = state_pval.values.flatten().copy()  # Flatten the array
    # flattened_qval = p_to_q(flattened_pval)
    # state_pval.loc[:] = flattened_qval.reshape(state_pval.shape) 

    # # if member_cutoff == 'auto':
    # def threshold_membership(membership):
    #     threshold = threshold_otsu(membership.values)
    #     binary_membership = membership >= threshold * auto_adjust
    #     return binary_membership
    # binary_memberships = state_memberships.apply(threshold_membership, axis = 1)
    # # else:

    members_idxs = binary_memberships.apply(lambda x: list(x.index[x]))
    members = {
        s:cells[members_idxs[s]] 
        for s in members_idxs.index
    }

    state_memberships.columns = [ad.uns['trajectories']['state_labels'][i] for i in state_memberships.columns]
    state_memberships.columns = [f'zscore: {s}' for s in state_memberships.columns]
    ad.obs[state_memberships.columns] = state_memberships.values
    sc.pl.umap(
        ad,
        color = state_memberships.columns,
        ncols = state_memberships.shape[1],
        size = pt_size,
        cmap = 'Spectral_r'
    )
    binary_memberships = binary_memberships.astype(int)
    binary_memberships.columns = [
        s.replace('zscore', 'binary')
        for s in state_memberships.columns
    ]
    ad.obs[binary_memberships.columns] = binary_memberships.values
    sc.pl.umap(
        ad,
        color = binary_memberships.columns,
        ncols = binary_memberships.shape[1],
        cmap = 'binary',
        size = pt_size
    )

    return estimator, representatives, members

#######################################
 ## Calculate Pseudotime Per State
#######################################

def plot_pseudotimes(ad, pseudotimes_df):
  
  n_states = pseudotimes_df.shape[1]
  fig, axs = plt.subplots(
      2, 
      pseudotimes_df.shape[1], 
      figsize = (5 * n_states, 10)
  )

  for i, state in enumerate(pseudotimes_df.columns):
      sc.pl.umap(
          ad,
          color = state,
          ax = axs[0, i],
          show = False,
          size = pt_size,
          cmap = 'Spectral_r'
      )
      axs[1, i].hist(
          ad.obs[state],
          bins = 100
      )

  plt.show()

# def select_connectivities(connectivities, n_neighbors=30):
#     # https://github.com/theislab/scvelo/blob/22b6e7e6cdb3c321c5a1be4ab2f29486ba01ab4f/scvelo/preprocessing/neighbors.py#L392
#     """TODO."""
#     C = connectivities.copy()
#     n_counts = (C > 0).sum(1).A1 if issparse(C) else (C > 0).sum(1)
#     n_neighbors = (
#         n_counts.min() if n_neighbors is None else min(n_counts.min(), n_neighbors)
#     )
#     rows = np.where(n_counts > n_neighbors)[0]
#     cumsum_neighs = np.insert(n_counts.cumsum(), 0, 0)
#     dat = C.data

#     for row in rows:
#         n0, n1 = cumsum_neighs[row], cumsum_neighs[row + 1]
#         rm_idx = n0 + dat[n0:n1].argsort()[::-1][n_neighbors:]
#         dat[rm_idx] = 0
#     C.eliminate_zeros()
#     return C

# def smooth_over_neighbors(x, connectivities):
#     x_smoothed = pd.Series(
#         csr_matrix.dot(connectivities, x),
#         index = x.index
#     )
#     return x_smoothed

def clip_dpt(dpt, percentage):
    bottom_percentile = np.quantile(dpt, percentage)
    top_percentile = np.quantile(dpt, 1 - percentage)
    # print(f'clipping pseudotimes bellow {bottom_percentile} and above {top_percentile}')
    
    dpt[dpt > top_percentile] = top_percentile
    dpt[dpt < bottom_percentile] = bottom_percentile
    return dpt
  
var_scale_dpt = lambda dpt: dpt / np.nanstd(dpt)
  
def minmax_scale_dpt(dpt):
    dpt = dpt - np.nanmin(dpt)
    dpt = dpt / np.nanmax(dpt)
    return dpt

def quantile_normalize(df):
    df_sorted = df.copy()
    for col in df_sorted.columns:
        df_sorted[col] = np.sort(df_sorted[col])
    rank_mean = df_sorted.mean(axis=1)

    for col in df.columns:
        match_idxs = (df[col].rank(method="first") - 1).astype(int)
        df[col] = rank_mean[match_idxs].values

    return df

def get_state_psuedotime(ad, kernel, initial_reps, terminal_reps):

  def cell_pseudotimes(ad, estimator, cells, dpt_k):
      eigenvector = estimator.eigendecomposition['V_r']
      eigenvalues = estimator.eigendecomposition['D']
      ad.obsm['X_diffmap'] = eigenvector
      ad.uns['diffmap_evals'] = eigenvalues

      pts = []
      for cell in tqdm.tqdm(cells):
          idx = list(ad.obs_names).index(cell)
          ad.uns['iroot'] = idx
          sc.tl.dpt(ad, n_dcs = dpt_k, copy = False)
          pt = ad.obs['dpt_pseudotime'].astype(np.float64)
          # pt = var_scale_dpt(pt)
          pt = minmax_scale_dpt(pt)
          pts.append(pt)
          
      pts_df = pd.concat(pts, axis = 1)
      return pts_df

  def state_pseudotimes(cells, kernel, terminal = False, dpt_k = 10):
      kernel = kernel.copy()
      # for terminal states flip the transition matrix to get reverse arrows
      if terminal:
          kernel.transition_matrix = kernel.transition_matrix.T

      pts = pd.DataFrame(columns = cells)

      fwd_estimator = CFLARE(kernel)
      fwd_estimator.compute_eigendecomposition(k = dpt_k)
      s_pts = cell_pseudotimes(ad, fwd_estimator, cells, dpt_k)
      s_pts.columns = cells

      # correct so pt equals 1 at terminal state
      if terminal:
          s_pts = 1 - s_pts

      return s_pts

  # Calculate pseudotime from individual starting or 'ending' cells
  rep_pseudotime = {
      state:state_pseudotimes(initial_reps[state], kernel)
      for state in initial_reps.keys()
  }
  rep_pseudotime.update(
      {
          state:state_pseudotimes(terminal_reps[state], kernel, terminal = True)
          for state in terminal_reps.keys()
      }
  )
  # Take mean pseudotime for each state and quantile normalize among states
  state_pseudotime = {
      state:pts.mean(axis = 1)
      for state,pts in rep_pseudotime.items()
  }
  state_pseudotime = pd.DataFrame(state_pseudotime)
  state_pseudotime = quantile_normalize(state_pseudotime)
  state_pseudotime.columns = [f"pseudotime: {s}" for s in state_pseudotime.columns]
  state_pseudotime['pseudotime: global'] = minmax_scale_dpt(state_pseudotime.mean(axis = 1))

  return state_pseudotime

#######################################
 ## Calculate Pseudotime Per Trajectories
#######################################

def interpolate_trajectories(ad, trajectories, state_residents, pseudotime_clip = 0, interpolation_method = None, interpolation_weight = 1):
    n_cells = ad.shape[0]

    def interpolate_startend(ad, trajectory):
        start_state, end_state = trajectory

        cells = state_residents[start_state].append(state_residents[end_state])
        n_initial = len(state_residents[start_state])
        n_terminal = len(state_residents[end_state])
        trajectory_times = ad.obs[[f'pseudotime: {start_state}', f'pseudotime: {end_state}']]
        trajectory_times = trajectory_times.loc[cells]
        trajectory_times.columns = ['start_pseudotime', 'end_pseudotime']
        trajectory_times = trajectory_times.apply(minmax_scale_dpt, axis = 0)

        if pseudotime_clip > 0:
            trajectory_times = trajectory_times.apply(lambda x: clip_dpt(x, percentage = pseudotime_clip), axis = 0)
            trajectory_times = trajectory_times.apply(minmax_scale_dpt, axis = 0)
            
        trajectory_times = trajectory_times.apply(var_scale_dpt, axis = 0)
        trajectory_times = trajectory_times.apply(minmax_scale_dpt, axis = 0)

        if interpolation_method == 'quantile':    
            trajectory_times = quantile_normalize(trajectory_times)
        elif interpolation_method == 'rank':
            # weighted average by how close cell is to start or end
            def rank_pseudotime(times, terminal = False):
                sorted_times = np.argsort(times) if not terminal else np.argsort(-times)
                ranks = np.empty_like(sorted_times)
                ranks[sorted_times] = np.arange(len(times))
                ranks = ranks.astype(np.float64)
                ranks = ranks / np.float64(len(ranks))

                return ranks
            cell_ranks = trajectory_times.copy()
            cell_ranks = trajectory_times.apply(rank_pseudotime, axis = 0)
            cell_ranks = cell_ranks[~cell_ranks.index.duplicated(keep='first')]
            cell_ranks = cell_ranks.loc[trajectory_times.index.tolist()]
            state_weights = cell_ranks.T / cell_ranks.sum(axis = 1).values
            state_weights = state_weights**interpolation_weight
            state_weights = state_weights / state_weights.sum(axis = 0)
            trajectory_times = trajectory_times * state_weights.T
        elif interpolation_method == 'percentage':
            state_weights = trajectory_times.values
            state_weights = trajectory_times.apply(lambda x: x / x.max(), axis = 1)
            state_weights = state_weights**interpolation_weight
            state_weights = state_weights / state_weights.sum(axis = 0)
            state_weights = pd.DataFrame(
                state_weights,
                index = trajectory_times.index
            )
            state_weights.columns = trajectory_times.columns
            trajectory_times = trajectory_times * state_weights

        # weight so each state will contribute equality even
        # if there's a lot more cells in the inital stat than the terminal state
        # weight_start = (n_initial + n_terminal) / n_initial
        # weight_end = (n_initial + n_terminal) / n_terminal
        # total_weight = weight_start + weight_end
        # # trajectory_time = trajectory_times.mean(axis = 1)
        # trajectory_times['start_pseudotime'] *= weight_start / total_weight
        # trajectory_times['end_pseudotime'] *= weight_end / total_weight
        # trajectory_time = trajectory_times.sum(axis = 1)
        trajectory_time = trajectory_times.mean(axis = 1)

        trajectory_time = clip_dpt(trajectory_time, percentage = pseudotime_clip),
        # trajectory_time = var_scale_dpt(trajectory_time) 
        trajectory_time = minmax_scale_dpt(trajectory_time)

        trajectory_time = pd.Series(trajectory_time.reshape(-1))
        trajectory_time.index = trajectory_times.index
        return trajectory_time

    trajectory_pseudotimes = pd.DataFrame(index = ad.obs_names)
    for i in range(trajectories.shape[0]):
        trajectory = trajectories.iloc[i]
        trajectory = trajectory['from'], trajectory['to']
        trajectory_key = trajectories.index[i]
        trajectory_pseudotime = interpolate_startend(ad, trajectory)
        trajectory_pseudotimes.loc[trajectory_pseudotime.index, trajectory_key] = trajectory_pseudotime
        # trajectory_pseudotimes.loc[trajectory_pseudotime.index, trajectory_key] = ad.obs[f'pseudotime_{trajectory[0]}']

    return trajectory_pseudotimes

def get_trajectory_pseudotimes(ad, kernel, estimator, trajectories, state_reps, state_residents, pseudotime_clip = 0, interpolation_method = None, interpolation_weight = 1):
    trajectories = ad.uns['trajectories']['transitions']
    initial_states = set(trajectories['from'])
    initial_states = list(initial_states)
    terminal_states = set(trajectories['to'])
    terminal_states = list(terminal_states)
 
    # Calculate Pseudotime for each state
    state_pseudotime = get_state_psuedotime(
        ad,
        kernel,
        {s:state_reps[s] for s in initial_states}, 
        {s:state_reps[s] for s in terminal_states}
    )
    ad.obs.loc[state_pseudotime.index, state_pseudotime.columns] = state_pseudotime.values
    plot_pseudotimes(ad, state_pseudotime)

    # Interpolate between two states to get trajectory pseudotime
    trajectory_pseudotimes = interpolate_trajectories(ad, trajectories, state_residents, pseudotime_clip, interpolation_method, interpolation_weight)
    ad.obs.loc[trajectory_pseudotimes.index, trajectory_pseudotimes.columns] = trajectory_pseudotimes.values
    
    plot_pseudotimes(ad, trajectory_pseudotimes)

    return ad

def make_parser():
    parser = configargparse.ArgParser(
        description="."
    )
    parser.add_argument(
        "--programs_dir",
        type=str,
        help="path to the output, concatenated h5ad file."
    )
    parser.add_argument(
        "--program",
        type=int,
        help="index of program."
    )

    return parser

def main():
    parser = make_parser()
    args = parser.parse_args()

    ad = make_program_kernel(args.path_to_h5ad, args.program_id)
    ad.write_h5ad(
        osp.join('/group/mouse_vc/analysis/032025/osteo_data/factorization', f'ad_{args.program_id}.h5ad')
    )

if __name__ == "__main__":
    main()
