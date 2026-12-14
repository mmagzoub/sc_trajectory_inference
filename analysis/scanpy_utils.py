#!/bin/python

import pandas as pd
import numpy as np
import scanpy as sc
import anndata
from tqdm import tqdm

def pseudobulk_ad(
        ad, 
        groupby = ['Sample_ID', 'Celltype'], 
        obs_columns = ['Sample_ID', 'Batch_ID']
        ):

    ad.obs['pseudobulk_id'] = ad.obs[groupby].agg(lambda x: ' - '.join(x), axis = 1)
    bulk_ids = ad.obs['pseudobulk_id'].unique()
    bulk_counts = pd.DataFrame(
        np.zeros(shape = (ad.shape[1], len(bulk_ids))),
        columns = bulk_ids,
        index = ad.var_names
    )
    for bulk_id in bulk_ids:
        counts = ad[ad.obs.pseudobulk_id == bulk_id].layers['raw']
        bulk_counts.loc[:, bulk_id] = counts.sum(axis = 0)

    copy_obs = ad.obs[['pseudobulk_id'] + obs_columns].copy()
    copy_obs = copy_obs.reset_index(drop = True)
    copy_obs = copy_obs[~copy_obs.duplicated()]
    copy_obs = copy_obs.set_index('pseudobulk_id')

    ad_bulk = anndata.AnnData(
        X = bulk_counts.T,
        obs = copy_obs,
        var = ad.var
    )
    sc.pp.normalize_total(ad_bulk, target_sum = 1e6)
    sc.pp.log1p(ad_bulk)
    
    return ad_bulk

def model_neighbors(ad, model_key = 'scvi', k = 30, min_dist = 1, spread = 0.5, metric = 'cosine'):
    # get neighborhoods
    rep = f'X_{model_key}'
    sc.pp.neighbors(
        ad, 
        n_neighbors = k, 
        use_rep = rep,
        metric = metric,
        key_added = model_key
    )

    ad.obsp['connectivities'] = ad.obsp[f'{model_key}_connectivities'].copy() 
    ad.obsp['distances'] = ad.obsp[f'{model_key}_distances'].copy() 
    ad.uns['neighbors'] = ad.uns[model_key].copy()

    # get umap
    umap_og = ad.obsm['X_umap'].copy() if 'X_umap' in ad.obsm.keys() else None        
    sc.tl.umap(
        ad, 
        min_dist = min_dist, 
        spread = spread,
        neighbors_key = model_key,
    )
    ad.obsm[f'X_{model_key}_umap'] = ad.obsm['X_umap'].copy()
    if umap_og is not None:
        ad.obsm['X_umap'] = umap_og

    return ad

def cluster_range(ad, basis, step = 0.10, start = 0.1, end = 1.0, pt_size = 30):

    for r in tqdm(np.arange(start, end+step, step)):
        sc.tl.leiden(
            ad,
            resolution = r,
            key_added = f"leiden_r{r:.1f}",
            neighbors_key=basis
        )

    idxs = np.arange(ad.shape[0])
    np.random.shuffle(idxs)
    sc.pl.embedding(
        ad[idxs],
        basis = f'{basis}_umap',
        color = [f"leiden_r{r:.1f}" for r in np.arange(step, 1+step, step)],
        size = pt_size,
        sort_order = False
    )

    return ad