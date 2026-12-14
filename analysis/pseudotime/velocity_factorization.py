import anndata
import scanpy as sc

import pandas as pd
import numpy as np

import os.path as osp
# import nimfa

import matplotlib.pyplot as plt
import seaborn as sns

# from skimage.filters import threshold_otsu

import sys
sys.path += ['/home/mo/github_projects/vascular_calcification_sc/analysis']
from pseudotime import scvelo_tools as scv_tools
from pseudotime import my_plots
from pseudotime import slurm

import configargparse

# # Run the NMF factorization
# def velocity_factorization(ad, k = 10, init = "nndsvd", vkey = 'velocity'):
#     velocity_matrix = pd.DataFrame(
#         ad.layers[vkey].T,
#         index = ad.var_names
#     )
#     velocity_matrix.columns = ad.obs_names
    
#     # gene_std = velocity_matrix.std(axis = 1)
#     # velocity_matrix = velocity_matrix.div(gene_std, axis=0)
#     # velocity_matrix = np.log1p(np.abs(velocity_matrix) * 1e6) * np.sign(velocity_matrix)
#     flux_matrix = np.abs(velocity_matrix)
    
#     flux_nmf = nimfa.Nmf(
#         flux_matrix.values, 
#         # seed = "random",
#         seed = init,
#         rank = k,
#         max_iter = 100, 
#         # update = 'euclidean', # Update rule (you can try 'divergence')
#         # objective = 'fro'  # Objective function (you can try 'div')
#         update = 'divergence',
#         objective = 'div'
#     )
#     nmf_fit = flux_nmf()
#     basis = nmf_fit.basis()
#     basis_df = pd.DataFrame(basis, index = ad.var_names)

#     coefficients = nmf_fit.coef()
#     coefficients_df = pd.DataFrame(coefficients)
#     coefficients_df.columns = ad.obs_names
    
#     return basis_df, coefficients_df

# def infer_programs(ad, n_programs = 10, vkey = 'velocity', init = "nndsvd", col_annot = None):
#     velocity_programs, cell_weights = velocity_factorization(
#         ad,
#         k = n_programs,
#         vkey = vkey,
#         init = init
#     )
    
#     velocity_programs.columns = [f'program_NMF{c}' for c in velocity_programs.columns]
#     ad.var[velocity_programs.columns] = velocity_programs.loc[ad.var_names]
#     cell_weights.index = [f'coefficient_NMF{c}' for c in cell_weights.index]
#     weight_obs = cell_weights.T
#     ad.obs[weight_obs.columns] = weight_obs.loc[ad.obs_names]
        
#     # First component is not informative. Maybe noise?
#     # Would make sense given program 1 ~ PC1, since we're using nn svd for initialization
#     # velocity_programs = velocity_programs.iloc[:, 1:].copy()
#     # velocity_programs = velocity_programs.div(velocity_programs.std(axis = 1), 0)
#     # programs_scores = programs_scores.div(programs_scores.std(axis = 1), axis = 0)
#     # sns.clustermap(velocity_programs, cmap = 'viridis')
#     # plt.title('Velocity Programs')

#     return ad, velocity_programs, cell_weights

# def split_genesets(ad, programs_scores):
#     def filter_otsu(metric_df, axis = 0):
#         otsu_threshold = lambda x: x > threshold_otsu(x.values)
#         pass_filter = metric_df.apply(otsu_threshold, axis = axis)
    
#         return pass_filter

#     programs_scores = programs_scores.div(programs_scores.max(axis = 1), axis = 0)
#     # programs_scores /= programs_scores.std(axis = 0)
    
#     programs_genesets = filter_otsu(programs_scores)
#     programs_genesets.columns = [c.replace('program', 'geneset') for c in programs_genesets.columns]
#     ad.var[programs_genesets.columns] = programs_genesets.loc[ad.var_names]
    
#     plt.hist(programs_genesets.sum(axis = 1))
#     plt.title('N Programs Per Gene')
#     plt.show()
    
#     plt.hist(programs_genesets.sum(axis = 0))
#     plt.title('N Genes Per Program')
#     plt.show()
    
#     print( f'N Orphan Genes w/o progam: {(programs_genesets.sum(axis = 1) == 0).sum()}' )

#     return ad, programs_genesets

def get_program_velocities(ad, velocity_programs, program_genes, vkey = 'velocity', shrinkage = True, plot = True):
    # Calculate cleaned up velocity metrics from NMF  to bias transition matrix
    # Inference. This in effect it puts more emphasis (velocity magnitude) 
    # in areas where we expect to see transitioning cells between more stabel states 
    # which get higher probability mass.

    ad_programs = {}
    for program in range(0, velocity_programs.shape[1]):
        print(f'program: {program}')
        nmf_key = f'velocity_NMF{program}'
        bool_geneset = program_genes[f'geneset_NMF{program}']
        genes = list(program_genes.index[bool_geneset])
        print(f'{len(genes)} genes')
        ad_program = ad[:, genes].copy()
    
        # # for each progam calculate a relative score for each genes  
        # # Use to apply shrinkage on velocities (vector of genes for a given cell)
        # # Genes that are more import for program contribute more magnitude and direction 
        # # of velocity
        if shrinkage:
            program_scores = velocity_programs.loc[genes][f'program_NMF{program}']
            # scale based on magnitude of z score
            program_scores = abs(program_scores)
            # scale so on avg each gene has score of 1 
            program_scores *= len(genes) / program_scores.sum()
            print(f'shrinkage weights per gene - min: {program_scores.min()}, mean: {program_scores.mean()}, max: {program_scores.max()}')
            # for each gene multiply velocites by program score 
            program_velocity = ad_program.layers[vkey] * program_scores.values
            ad_program.layers[vkey] = program_velocity

            # max_velocity = velocity_programs.max(axis = 1)
            # program_scores = velocity_programs.div(max_velocity, axis = 0)
            # program_stdev = program_scores.std(axis = 0)
            # gene_scores /= np.std(gene_scores)
            # ad_program.layers[vkey] = ad_program.layers[vkey] * gene_scores.values
            # program_velocity /= program_velocit
            # program_genescores *= len(genes) / program_genescores.sum()
            # program_velocity = ad_program.layers[vkey] * program_genescores.values
            # ad_program.layers[vkey] = program_velocity

        # if plot:
        #     diverge_purple_green = sns.diverging_palette(150, 275, s=80, l=55, sep = 25, n=100)
        #     my_plots.plot_heatmap(    
        #         ad_program,
        #         transform = True,
        #         obs_annots = ['celltype_label', 'subtype_label'], 
        #         var_annots = ['fit_beta','fit_alpha', 'fit_gamma'],
        #         layer = vkey,
        #         cmap = diverge_purple_green
        #     )

        # Calculate each cell's total velocity length for a given program
        # Used to weight transition probabilities
        ad_program = scv_tools.velocity_graph(
            ad_program,
            # gene_subset = genes, 
            vkey = vkey,
            n_neighbors = 30
        )
        ad_programs[f'NMF{program}'] = ad_program
        if plot:
            scv_tools.plot_velocities(ad_program, vkey = vkey)

        # Add weighted velocities to full anndata for use by cellrank
        velocity_df = pd.DataFrame(
            np.zeros(ad.shape),
            index = ad.obs_names
        )
        velocity_df.columns = ad.var_names
        velocity_df.loc[ad_program.obs_names, ad_program.var_names] = ad_program.layers[vkey]
        ad.layers[nmf_key] = velocity_df.copy()
        ad.obs[f'length_{nmf_key}'] = ad_program.obs[f'{vkey}_length'].copy()
        ad.obs[f'confidence_{nmf_key}'] = ad_program.obs[f'{vkey}_confidence'].copy()

        graph_vals = ['velocity_graph', 'velocity_graph_neg', 'velocity_graph_uncertainties']
        for val in graph_vals:
            ad.uns[f'{nmf_key}_{val}'] = ad_program.uns[val].copy()

    return ad, ad_programs

def batch_program_velocity(ad, program_id, k = 23, vkey = 'velocity', xkey = 'generative_scvi', shrinkage = True, plot = True):
    velocity_programs = ad.var[[f'program_NMF{c}' for c in range(k)]]
    program_genes = ad.var[[f'geneset_NMF{c}' for c in range(k)]]

    print(f'program: {program_id}')
    bool_geneset = program_genes[f'geneset_NMF{program_id}']
    genes = list(program_genes.index[bool_geneset])
    print(f'{len(genes)} genes')
    ad_program = ad[:, genes].copy()

    if shrinkage:
        program_scores = velocity_programs.loc[genes][f'program_NMF{program_id}']
        # scale based on magnitude of z score
        program_scores = abs(program_scores)
        # scale so on avg each gene has score of 1 
        program_scores *= len(genes) / program_scores.sum()
        print(f'shrinkage weights per gene - min: {program_scores.min()}, mean: {program_scores.mean()}, max: {program_scores.max()}')
        # for each gene multiply velocites by program score 
        # program_velocity = ad_program.layers[vkey] * program_scores.values
        # ad_program.layers[vkey] = program_velocity
        # makes more sense to apply shrinkage to counts than on the velocity
        ad_program.layers[xkey] = ad_program.layers[xkey] * program_scores.values

    ad_program = scv_tools.velocity_graph(
        ad_program,
        vkey = vkey,
        n_neighbors = 30
    )

    return ad_program

def fit_batch(path_to_h5ad, program_id):
    ad = anndata.read_h5ad(path_to_h5ad)
    ad_out = batch_program_velocity(ad, program_id)

    return ad_out

def launch_batch_jobs(
    h5ad_path,
    n_programs, 
    batch_dir, 
    n_gb = 32
):
    jobs = []
    for i in range(n_programs):

        cmd = [
            "python /home/mo/github_projects/vascular_calcification_sc/analysis/pseudotime/velocity_factorization.py",
            f"--path_to_h5ad {h5ad_path}",
            f"--program_id {i}"
        ]
        cmd = " ".join(cmd)
        job = slurm.Job(
            cmd,
            name=f"factor_{i}",
            out_file=osp.join(batch_dir, f"factor_{i}.out"),
            err_file=osp.join(batch_dir, f"factor_{i}.err"),
            queue="standard",
            cpu=4,
            mem=(n_gb + 1) * 1000,
        )
        jobs += [job]
        
    slurm.multi_run(jobs, verbose=True)

    return

def gather_batches(ad, batch_dir, n_programs, vkey = 'velocity', plot = True):

    for program in range(n_programs):
        print(f'program: {program}')
        nmf_key = f'velocity_NMF{program}'
    
        ad_program = anndata.read_h5ad(
            osp.join(batch_dir, f'ad_{program}.h5ad')
        )
        if plot:
            scv_tools.plot_velocities(ad_program, vkey = vkey)

        # Add weighted velocities to full anndata for use by cellrank
        velocity_df = pd.DataFrame(
            np.zeros(ad.shape),
            index = ad.obs_names
        )
        velocity_df.columns = ad.var_names
        velocity_df.loc[ad_program.obs_names, ad_program.var_names] = ad_program.layers[vkey]
        ad.layers[nmf_key] = velocity_df.copy()
        ad.obs[f'length_{nmf_key}'] = ad_program.obs[f'{vkey}_length'].copy()
        ad.obs[f'confidence_{nmf_key}'] = ad_program.obs[f'{vkey}_confidence'].copy()

        graph_vals = ['velocity_graph', 'velocity_graph_neg', 'velocity_graph_uncertainties']
        for val in graph_vals:
            ad.uns[f'{nmf_key}_{val}'] = ad_program.uns[val].copy()
        
        del ad_program

    return ad


#####################

def plot_factorization(ad, velocity_programs, cell_coefficients, subsample = 1000, col_annot = 'celltype'):
    if subsample:
        sample_idx = np.random.choice(
            np.arange(cell_coefficients.shape[1]), 
            min(subsample, cell_coefficients.shape[1]),
            replace=False
        )
        print(max(sample_idx))
        cell_coefficients = cell_coefficients.iloc[:, sample_idx]
             
    ad = ad[list(cell_coefficients.columns)]
    # sns.clustermap(basis_df, cmap = 'viridis')
    # plt.show()
    
    colors = list(ad.obs[col_annot].unique())
    lut = dict(zip(
            colors,
            sns.color_palette("tab10", len(colors))
    ))
    col_colors = pd.Series([lut[c] for c in ad.obs[col_annot]])
    col_colors.index = ad.obs_names

    # TODO use plot heatmap instead
    plot_cells = pd.DataFrame(cell_coefficients)
    plot_cells.columns = ad.obs_names
    plot_cells = plot_cells.div(plot_cells.sum(axis = 0), axis = 1)
    sns.clustermap(plot_cells, col_colors = col_colors)
    plt.show()

    sns.clustermap(
        velocity_programs,
        cmap = 'viridis'
    )
    plt.show()
    
# for program in range(1, n_components):
#     nmf_key = f'velocit y_NFM{program}'

#     program_geneset = programs_genesets[f'geneset_NMF{program}']
#     genes = list(program_geneset[program_geneset].index)
#     ad_program = ad_cleaned[:, genes].copy()
    
#     # weight the lengths of the velocities by the program scores
#     weight_genes = ad_program.var[f'program_NMF{program}'].values
#     weight_genes /= weight_genes.sum()
#     weight_genes *= len(genes)
#     ad_program.layers[vkey] *= weight_genes
    
#     # Add weighted velocities to full anndata for use by cellrank
#     weighted_velocity = pd.DataFrame(
#         np.zeros(ad_cleaned.shape),
#         index = ad_cleaned.obs_names
#     )
#     weighted_velocity.columns = ad_cleaned.var_names
#     weighted_velocity.loc[ad_program.obs_names, ad_program.var_names] = ad_program.layers[vkey]
#     ad_cleaned.layers[nmf_key] = weighted_velocity.copy()

#     # Let's just plot these to see what they look like in scvelo
#     # before porting over to Cellrank
#     ad_program = velocity.velocity_graph(
#         ad_program, 
#         gene_subset = genes, 
#         vkey = nmf_key
#     )

#     fig, ax = plt.subplots(1, 2, figsize = (12, 7.5))
#     sc.pl.umap(
#         ad_program,
#         color = f'coefficient_NMF{program}',
#         size = 50,
#         ax = ax[0],
#         show = False
#     )
#     scv.pl.velocity_embedding_stream(
#         ad_program,
#         vkey = nmf_key,
#         color = f'{nmf_key}_length',
#         basis = 'umap', 
#         size = 50,
#         ax = ax[1],
#         show = False,
#         cmap = 'coolwarm',
#         perc=[5, 95],
#     )
#     plt.show()

def make_parser():
    parser = configargparse.ArgParser(
        description="."
    )
    parser.add_argument(
        "--path_to_h5ad",
        type=str,
        help="path to the output, concatenated h5ad file."
    )
    parser.add_argument(
        "--program_id",
        type=int,
        help="index of program."
    )

    return parser

def main():
    parser = make_parser()
    args = parser.parse_args()

    ad = fit_batch(args.path_to_h5ad, args.program_id)
    ad.write_h5ad(
        osp.join('/group/mouse_vc/analysis/032025/osteo_data/factorization', f'ad_{args.program_id}.h5ad')
    )

if __name__ == "__main__":
    main()