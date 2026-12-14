#!/bin/python
import os.path as osp
import os
import warnings
import tqdm as tqdm
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import anndata
import scanpy as sc
import scvelo as scv

import scvi
from scvi.utils import track
from contextlib import redirect_stdout
from scvi.external.velovi._model import _compute_directional_statistics_tensor
import torch

import sys
sys.path += ['/home/mo/github_projects/vascular_calcification_sc/analysis']
from pseudotime import scvelo_tools as scv_tools

from skimage.filters import threshold_otsu
from scipy.stats import rankdata

import io

#######################################
 ## veloVI
#######################################

def results_veloVI(ad, veloVI_model, vkey = "velocity", n_samples = 100, gene_subset = None):


    latent_time = veloVI_model.get_latent_time(n_samples = n_samples)
    velocities = veloVI_model.get_velocity(n_samples = n_samples, velo_statistic = "mean")
    
    t = latent_time
    scaling = 20 / t.max(0)
    
    ad.layers[vkey] = velocities / scaling
    ad.layers[f"latent_time_{vkey}"] = latent_time
    
    ad.var["fit_alpha"] = veloVI_model.get_rates()["alpha"] / scaling
    ad.var["fit_beta"] = veloVI_model.get_rates()["beta"] / scaling
    ad.var["fit_gamma"] = veloVI_model.get_rates()["gamma"] / scaling
    ad.var["fit_t_"] = (
        torch.nn.functional.softplus(veloVI_model.module.switch_time_unconstr)
        .detach()
        .cpu()
        .numpy()
    ) * scaling
    ad.layers["fit_t"] = latent_time.values * np.array(scaling)[np.newaxis, :]
    ad.var['fit_scaling'] = 1.0
    # just in case these are still around from and scvelo 
    ad.var['fit_u0'] = 0
    ad.var['fit_s0'] = 0
    
    return ad

def score_genes_veloVI(ad, veloVI_model, groupby = 'celltype_label'):
    perm_df, _ = veloVI_model.get_permutation_scores(
        labels_key = groupby, 
        adata = ad
    )
    ad.var["permutation_score"] = perm_df.max(1).values
    ad.var['velovi_rank'] = rankdata(-1*ad.var.permutation_score)

    gene_stats = ad.var[['permutation_score']]
    gene_stats = gene_stats[~pd.isna(gene_stats['permutation_score'])]
    gene_stats['rank'] = rankdata(gene_stats['permutation_score'])
    
    genes_threshold = threshold_otsu(gene_stats['permutation_score'].values)
    # ad.var['velovi_pass'] = ad.var['permutation_score'] >= genes_threshold
    # genes_with_signal = ad.var_names[ad.var.velovi_pass]
    # print(f'found {len(genes_with_signal)} genes with signal')
    
    ax = sns.lineplot(
        x = 'rank',
        y = 'permutation_score',
        data = gene_stats
    )
    ax.axhline(
        y = genes_threshold, 
        xmin = 0, 
        xmax = gene_stats.shape[0], 
        color = 'red'
    )
    plt.show()

    return ad

# def clean_veloVI(ad, veloVI_model, vkey = 'cleaned', groupby = 'celltype_label'):
    
#     ad = score_genes_veloVI(ad, veloVI_model, groupby = groupby)
#     ad = results_veloVI(
#         ad,
#         veloVI_model,
#         vkey = vkey,
#         gene_subset = ad.var_names[ad.var.velovi_pass]
#     )

    return ad

def quantify_uncertainty_veloVI(ad, veloVI_model, approx = True, n_samples = 100):
    
    def compute_extrinisic_uncertainty(adata, vae) -> pd.DataFrame:
    
        extrapolated_cells_list = []
        for i in range(n_samples):
            with io.StringIO() as buf, redirect_stdout(buf):
                # vkey = "velocities_velovi_{i}".format(i=i)
                # v = vae.get_velocity(n_samples=n_samples, velo_statistic="mean")
                adata.layers[vkey] = v
                scv.tl.velocity_graph(
                    adata, 
                    vkey=vkey,
                    sqrt_transform=False, 
                    # approx=True,
                    approx = False
                    # TODO: this should be modifiable in later versions
                    # show_progress_bar = False
                )
                
                t_mat = scv.utils.get_transition_matrix(
                    adata, vkey=vkey, self_transitions=True, use_negative_cosines=True
                )
                extrapolated_cells = np.asarray(t_mat @ adata.layers["Ms"])
                extrapolated_cells_list.append(extrapolated_cells)
                
        extrapolated_cells = np.stack(extrapolated_cells_list)
        out = _compute_directional_statistics_tensor(
            extrapolated_cells,
            n_jobs=-1,
            n_cells=adata.n_obs
        )
        
        return out

    ad = ad.copy()
    ext_uncertainty_df, _ = compute_extrinisic_uncertainty(ad, veloVI_model)
    for c in ext_uncertainty_df.columns:
        ad.obs[c + "_extrinisic"] = np.log10(ext_uncertainty_df[c].values)
    
    uncertainty_df, _ = veloVI_model.get_directional_uncertainty(n_samples = n_samples)
    for c in uncertainty_df.columns:
        ad.obs[c + "_intrinsic"] = np.log10(uncertainty_df[c].values)

    uncertainty = ad.obs[[
        "directional_cosine_sim_variance_intrinsic", 
        "directional_cosine_sim_variance_extrinisic"
    ]]
    uncertainty.columns = ['intrinsic_variance', 'extrinsic_variance']
    uncertainty = np.abs(uncertainty)

    return uncertainty



