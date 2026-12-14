import anndata
import scanpy as sc

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns

from scipy.stats import rankdata

###########################
# Heatmaps
###########################

def zscore_transform(data, scale_fn):
    if type(data) is np.ndarray:
        data = pd.DataFrame(data)
        data = data.T
        gene_scale = data.apply(scale_fn, axis = 1)
        data = data.div(gene_scale, axis=0)    
    else:
        data = data / scale_fn(data)
        
    data = np.log1p(np.abs(data) * 1e6) * np.sign(data)

    return data

def continuous_annot(values, palette='viridis'):
 
  vmin = np.nanmin(values)
  vmax = np.nanmax(values)

  cmap = sns.color_palette(palette, as_cmap=True)
  norm = plt.Normalize(vmin=vmin, vmax=vmax)
  lut = {value: cmap(norm(value)) for value in values}
  bar_colors = pd.Series(
      [
          lut[value] if not pd.isna(value)
          else (1, 1, 1)
          for value in values
      ]
  )
  bar_colors.index = values

  handles = [Patch(facecolor=cmap(i/10)) for i in range(11)]

  return {'color': bar_colors, 'lut': lut, 'handles': handles}
    
def categorical_annot(labels, palette = 'tab10'):
    n_labels = len(set(labels))
    
    if type(labels) is pd.core.series.Series and type(labels.dtype) is pd.core.dtypes.dtypes.CategoricalDtype:
        unique_labels = list(labels.cat.categories)
    else:
        unique_labels = set(labels)
    
    lut = dict(zip(unique_labels, sns.color_palette(palette, n_colors = n_labels)))
    lut[np.nan] = (1, 1, 1)
    bar_colors = pd.Series([lut[label] for label in labels])
    bar_colors.index = labels
    handles = [Patch(facecolor=lut[name]) for name in lut]
    
    return {'color':bar_colors, 'lut':lut, 'handles':handles}

def plot_heatmap(ad, transform = False, transform_fn = np.mean, subsample = 1000, cmap = None, center = 0, layer = None, obs_annots = None, var_annots = None):
        
    if subsample:
        sample_idx = np.random.choice(ad.shape[0], 1000, replace=False)
        ad = ad[sample_idx]

    def obs_color(annot):
        obs_annot = categorical_annot(ad.obs[annot])
        obs_color, obs_lut, obs_handles = obs_annot['color'], obs_annot['lut'], obs_annot['handles']
        obs_color.index = ad.obs_names

        return obs_color

    def var_color(annot):
        # var_vals = rankdata(ad.var[annot], nan_policy = 'omit')
        var_vals = rankdata(ad.var[annot])
        # var_vals = np.log1p(ad.var[annot])
        # var_vals = zscore_transform(ad.var[annot], np.nanmax)
        var_vals = pd.Series(var_vals, index = ad.var_names)
        # var_vals = var_vals.fillna(0)
        var_annot = continuous_annot(var_vals)
        var_colors, var_lut, var_handles = var_annot['color'], var_annot['lut'], var_annot['handles']
        var_colors.index = ad.var_names

        return var_colors
    
    if obs_annots:
        obs_annots = [obs_annots] if type(obs_annots) is str else obs_annots
        obs_colors = [obs_color(annot) for annot in obs_annots]
    else:
        obs_colors = None

    if var_annots:
        var_annots = [var_annots] if type(var_annots) is str else var_annots
        var_colors = [var_color(annot) for annot in var_annots]
    else:
        var_colors = None

    if layer:
        heatmap_data = pd.DataFrame(ad.layers[layer].T)
    else:
        heatmap_data = pd.DataFrame(ad.X.T.toarray())
        print(heatmap_data.shape)
    heatmap_data.index = ad.var_names
    heatmap_data.columns = list(ad.obs_names)
    if transform:
        heatmap_data = zscore_transform(heatmap_data, transform_fn)
    
    vals = np.abs(heatmap_data[heatmap_data != 0])
    extreme = np.nanpercentile(vals, 0.995)

    sns.clustermap(
        heatmap_data,
        center = center,
        col_colors = obs_colors,
        row_colors = var_colors,
        cmap = cmap,
        tree_kws={"linewidths": 0},
    )

###########################
# Umaps
###########################

def fig2array(fig):
    fig.canvas.draw()
    buf = fig.canvas.tostring_rgb()
    ncols, nrows = fig.canvas.get_width_height()
    return np.frombuffer(buf, dtype=np.uint8).reshape(nrows, ncols, 3)

def plot_figures(figures, r, c, figsize = (15, 15)):
    fig, axs = plt.subplots(ncols=c, nrows=r, figsize = figsize)
    for i, ax in enumerate(axs.flatten()):
        if i < len(figures):
            ax.imshow(fig2array(figures[i]))
            ax.axis('off') 
        else:
            ax.set_visible(False)
            
    plt.tight_layout(pad = 0)
    plt.show()

def plot_timeseries(ad, timepoint_var, basis = 'umap'):
    timepoints = ad.obs[timepoint_var].cat.categories.tolist()

    sc.tl.embedding_density(
        ad,
        basis = basis, 
        groupby = timepoint_var,
        key_added = 'embedding_density'
    )
    
    umap = ad.obsm[f'X_{basis}']
    x_min, x_max = umap[:, 0].min(), umap[:, 0].max()
    y_min, y_max = umap[:, 1].min(), umap[:, 1].max()
    
    t_figures = []
    for t in timepoints:
        t_fig = sc.pl.embedding(
            ad[ad.obs[timepoint_var] == t],
            basis = basis,
            title = str(t),
            color = 'embedding_density',
            legend_loc = 'none',
            show = False,
            return_fig = True,
            size = 100
        )
        plt.xlim(x_min, x_max)
        plt.ylim(y_min, y_max)
        plt.close()
        t_figures.append(t_fig)
    
    plot_figures(t_figures, 1, len(t_figures), figsize = (20, 7.5))

def umap_to_grid(
        ad,
        cell_subset = None, 
        fill_filter = 0, 
        color = None,
        basis = 'X_umap', 
        bins = 100,
        method = np.sum,
        sigma = 2.5,
    ):
    if cell_subset is not None:
        cell_subset = list(cell_subset)
        filter_subset = list(set(ad.obs_names).difference(cell_subset))

    umap_points = pd.DataFrame(
        ad.obsm['X_umap'].copy(),
        columns = ['umap_x', 'umap_y'],
        index = ad.obs_names
        )
    umap_points['x_bin'] = pd.cut(umap_points['umap_x'], bins=bins)
    umap_points['y_bin'] = pd.cut(umap_points['umap_y'], bins=bins)
    midpoint = lambda x: (x.left + x.right) / 2
    umap_points['x_midpoint'] = umap_points['x_bin'].apply(midpoint)
    umap_points['y_midpoint'] = umap_points['y_bin'].apply(midpoint)
    umap_points = umap_points[['x_midpoint', 'y_midpoint']]

    umap_bins = umap_points[~umap_points.duplicated()].reset_index(drop = True)
    umap_bins['bin'] = [f'bin_{i}' for i in np.arange(umap_bins.shape[0])]
    umap_cells = umap_points.index
    umap_points = umap_points.merge(umap_bins, on = ['x_midpoint', 'y_midpoint'], how = 'left')
    umap_points.index = umap_cells

    if color:
        values = sc.get.obs_df(ad, keys = color)
        values = values.astype(np.float32)
        if cell_subset:
            values.loc[filter_subset, color] = fill_filter
        umap_points = umap_points.merge(
            values,
            left_index = True,
            right_index = True
        )
    else:
        color = 'density'
        umap_points['density'] = 1
        if cell_subset is not None:
            umap_points.loc[filter_subset, 'density'] = 0
    

    umap_grid = pd.DataFrame(
        umap_points.groupby('bin')[color].agg(method),
    )
    umap_bins = umap_bins.set_index('bin')
    umap_grid['umap_x'] = umap_bins.loc[umap_grid.index, 'x_midpoint']
    umap_grid['umap_y'] = umap_bins.loc[umap_grid.index, 'y_midpoint']

    umap_grid = umap_grid.pivot(index = 'umap_y', columns = 'umap_x', values = color)
    rows, cols = list(umap_grid.index), list(umap_grid.columns)
    rows = sorted(rows, reverse = True)
    cols = sorted(cols, reverse = True)
    umap_grid = umap_grid.loc[rows, cols] 

    umap_grid = umap_grid.fillna(0)
    smoothed_bins = umap_grid.copy()
    umap_grid = gaussian_filter(umap_grid, sigma=sigma)

    # map smoothed value back to cell
    smoothed_bins.data = umap_grid
    smoothed_bins = smoothed_bins.reset_index()
    smoothed_bins = smoothed_bins.melt(
        id_vars = 'umap_y',
        value_vars = smoothed_bins.columns,
        value_name = color
    )
    umap_points = umap_points.drop(columns = color)
    umap_points = umap_points.rename(columns = {'y_midpoint': 'umap_y' , 'x_midpoint': 'umap_x' })
    umap_cells = umap_points.index
    umap_points = umap_points.merge(smoothed_bins, how = 'left', on = ['umap_x', 'umap_y'])
    umap_points.index = umap_cells

    return umap_grid, umap_points[color]

def umap_smooth_raster(
        ad, 
        color = None, 
        cmap = 'terrain',
        cell_subset = None, 
        fill_filter = 0, 
        basis = 'X_umap', 
        bins = 100,
        method = np.sum,
        sigma = 2.5,
        ax = None,
        title = None
    ):

    umap_grid, umap_points = umap_to_grid(
        ad,
        color = color,
        cell_subset = cell_subset, 
        fill_filter = fill_filter, 
        basis = basis, 
        bins = bins,
        method = method,
        sigma = sigma,
    )

    x = np.arange(umap_grid.shape[1])  # Assuming x varies along columns
    y = np.arange(umap_grid.shape[0])  # Assuming y varies along rows
    y = y[::-1]
    # x = x[::-1]
    X, Y = np.meshgrid(x, y)

    # xmin, xmax = ad.obsm[basis][:, 0].min(), ad.obsm[basis][:, 0].max()
    # ymin, ymax = ad.obsm[basis][:, 1].min(), ad.obsm[basis][:, 1].max()
    xmin, xmax = x.min(), x.max()
    ymin, ymax = y.min(), y.max()
    
    extent_raster = (xmin, xmax, ymin, ymax)
    extent_countour = (xmin, xmax, ymin, ymax)
    
    umap_grid = np.where(umap_grid == 0, np.nan, umap_grid)
    if ax:
        ax.imshow(umap_grid, cmap = cmap, aspect = "equal", extent = extent_raster)
        ax.contour(X, Y, umap_grid**2,  colors = 'white', extent = extent_countour, linestyle = 'dashed', levels = 5)
        ax.invert_xaxis()
        ax.set_xlim((xmin, xmax))
        ax.set_ylim((ymin, ymax))
        ax.axis("off")
        if title is not None:
            ax.set_title(title, fontsize = 16)
    else:
        plt.imshow(umap_grid, cmap = cmap, extent = extent_raster)
        plt.contour(X, Y, umap_grid**2,  colors = 'white', extent = extent_countour, linestyle = 'dashed', levels = 5)
        plt.ylim((ymin, ymax))
        plt.xlim((xmin, xmax))
        plt.axis("off")
        plt.show()
        if title is not None:
            plt.title(title, fontsize = 16)


def umap_smooth_points(
        ad, 
        color = None, 
        cmap = 'terrain',
        cell_subset = None, 
        fill_filter = 0, 
        basis = 'X_umap', 
        bins = 100,
        method = np.sum,
        sigma = 2.5,
        ax = None,
        title = None,
        pt_size = 30
):

    umap_grid, umap_points = umap_to_grid(
        ad,
        color = color,
        cell_subset = cell_subset, 
        fill_filter = fill_filter, 
        basis = basis,
        bins = bins,
        method = method,
        sigma = sigma,
    )

    ad.obs['plot_color'] = umap_points[ad.obs_names]
    sc.pl.umap(
        ad,
        color = 'plot_color',
        size = pt_size,
        ax = ax,
        show = False,
        title = title,
        cmap = cmap
    )
    

