import anndata
import scanpy as sc

import scvi
from scvi.utils import track
from contextlib import redirect_stdout
from scvi.external.velovi._model import _compute_directional_statistics_tensor
import torch

import matplotlib.pyplot as plt
import numpy as np

import math

from sklearn.model_selection import train_test_split

ESTOP = {
    "early_stopping_metric": "elbo",
    "save_best_state_metric": "elbo",
    "reduce_lr_on_plateau": True,
    "patience": 50,
    "lr_patience": 20,
    "threshold": 0,
}

##################
# Util functions
##################

def plot_losses(model):

    def plot_metrics(metrics, colors, title):
        ax = plt.subplot()
        ax.plot(
            model.history[metrics[0]],
            label="train",
            color=colors[0],
            linewidth=2,
        )
        ax.plot(
            model.history[metrics[1]],
            label="train",
            linestyle="--",
            color=colors[1],
            linewidth=2,
        )
        plt.title(title)
        plt.show()

    # plot_metrics(
    #     ('train_loss_epoch', 'validation_loss'),
    #     ("pink", "darkred"),
    #     'loss'
    # )
    plot_metrics(
        ("reconstruction_loss_train", "reconstruction_loss_validation"),
        ("lightblue", "blue"),
        'reconstruction loss'
    )
    plot_metrics(
        ('kl_local_train', 'kl_local_validation'),
        ("yellow", "gold"),
        'KL loss'
    )
    plot_metrics(
        ('elbo_validation', 'elbo_train'),
        ("lightgreen", "darkgreen"),
        'elbo loss'
    )
    if 'validation_classification_loss' in model.history.keys():
         plot_metrics(
            ('validation_classification_loss', 'train_classification_loss'),
            ("violet", "purple"),
            'classification loss'
        )
    
##################
# scvitools models
##################

def train_scVI(
    ad, 
    layer = 'raw',
    gene_likelihood = 'nb',
    library_size = 1e6,
    pretrained_model = None,
    n_hidden = 256, 
    n_latent = 64, 
    n_layers = 1, 
    continous_covariates = None, 
    categorical_covariates = None, 
    estop = ESTOP,
    max_epochs = 1000,
    lr = 1e-3,
    train_size = 0.9,
    model_key = 'scvi',
):
    # Stratify by Mouse
    # Equal proportion of cells in train/valid for each mouse
    # idx_train, idx_validation = train_test_split(
    #     np.arange(ad.shape[0]), 
    #     test_size = 1 - train_size, 
    #     random_state = 1, 
    #     stratify = ad.obs['Sample_ID']
    # )
    # idx_ordered = np.hstack([idx_train, idx_validation])
    # ad = ad[idx_ordered].copy()

    # train model
    scvi.model.SCVI.setup_anndata(
        ad,
        layer = layer,
        batch_key = "Sample_ID",
        continuous_covariate_keys = continous_covariates,
        categorical_covariate_keys = categorical_covariates
    )
    
    if pretrained_model is None:
        scvi_model = scvi.model.SCVI(
            ad,
            n_hidden = n_hidden,
            n_latent = n_latent,
            n_layers = n_layers,
            dropout_rate = 0.10,
            gene_likelihood = gene_likelihood,
            use_layer_norm = "both",
            use_batch_norm = "none",
            encode_covariates = True
        )
    elif type(pretrained_model) is str:
        scvi_model = scvi.model.SCVI.load(
            pretrained_model,
            adata = ad
        )
    else:
        scvi_model = pretrained_model

    scvi_model.train(
        train_size = train_size,
        max_epochs = max_epochs,
        plan_kwargs = {"lr" : lr}, 
        # datasplitter_kwargs = {'indices':idx_validation},
        # TODO: this should be implemented in the future 
        # For now handle by ordering cells according to splits
        # shuffle_set_split = False,
        early_stopping = estop,        
    )

    ad.obsm[f"X_{model_key}"] = scvi_model.get_latent_representation(ad)
    ad.layers[f"generative_{model_key}"] = scvi_model.get_normalized_expression(ad, library_size=library_size)

    return ad, scvi_model

def train_lamannoVI(
    ad,
    counts_layer = 'raw',
    spliced_layer = 'spliced',
    unspliced_layer = 'unspliced',
    library_size = 1e6,
    pretrained_model = None,
    n_hidden = 256, 
    n_latent = 64, 
    n_layers = 1, 
    continous_covariates = None, 
    categorical_covariates = None, 
    estop = ESTOP,
    max_epochs = 1000,
    lr = 1e-3,
    train_size = 0.9,
    model_key = 'lamanno',
):

    if pretrained_model is None:
        ad, scvi_model = train_scVI(
            ad, 
            layer = counts_layer,
            library_size = library_size,
            pretrained_model = None,
            n_hidden = n_hidden, 
            n_latent = n_latent, 
            n_layers = n_layers, 
            continous_covariates = continous_covariates, 
            categorical_covariates = categorical_covariates, 
            estop = estop,
            max_epochs = max_epochs,
            lr = lr,
            train_size = train_size,
            model_key = f'{model_key}_counts',
        )
    elif type(pretrained_model) is str:
        scvi_model = scvi.model.SCVI.load(
            pretrained_model,
            adata = ad
        )
    else:
        scvi_model = pretrained_model
    
    def finetune_layer(ad, layer):

        ad.layers[counts_layer] = ad.layers[layer]
        ad, finetune_model = train_scVI(
            ad,
            pretrained_model = scvi_model,
            model_key = f'{model_key}_{layer}',
            continous_covariates = continous_covariates,
            categorical_covariates = categorical_covariates,
            lr = lr,
            max_epochs = max_epochs,
            estop = estop
        )
        return ad, finetune_model

    ad, unspliced_model = finetune_layer(ad, 'unspliced')
    ad, spliced_model = finetune_layer(ad, 'spliced')

    return ad, unspliced_model, spliced_model

def train_scANVI(
    ad,
    training_label, 
    pretrained_model,
    unlabeled_category = "Unknown", 
    mask_fraction = 0,
    n_hidden = 256, 
    n_latent = 64, 
    n_layers = 1, 
    continous_covariates = None, 
    categorical_covariates = None, 
    estop = ESTOP,
    max_epochs = 1000,
    lr = 1e-3,
    train_size = 0.9,
    model_key = 'scanvi',
):

    # If we have a label for every cell
    # mask out some so supervised task doesn't overfit
    if mask_fraction > 0:
        f'masking {mask_fraction} percent of provided labels'
        mask_index = np.random.choice(
            np.arange(ad.shape[0]), 
            math.floor(mask_fraction * ad.shape[0]), 
            replace=False
        )  
        mask_index = list(mask_index)
        ad_obs = ad.obs.copy()
        ad_obs.loc[ad.obs_names[mask_index], training_label] = 'Unknown'
        ad.obs = ad_obs

    # Stratify by celltype
    # Equal proportion of labeled unlabeled examples for each celltype
    idx_train, idx_validation = train_test_split(
        np.arange(ad.shape[0]),
        test_size = 1 - train_size, 
        random_state = 1, 
        stratify = ad.obs[training_label]
    )
    idx_ordered = np.hstack([idx_train, idx_validation])
    ad = ad[idx_ordered].copy()

    # train model
    scvi.model.SCANVI.setup_anndata(
        ad,
        labels_key = training_label,
        unlabeled_category = "Unknown",
        batch_key = "Sample_ID",
        continuous_covariate_keys = continous_covariates,
        categorical_covariate_keys = categorical_covariates
    )
    scvi_model = scvi.model.SCVI.load(
        pretrained_model,
        adata = ad
    )
    scanvi_model = scvi.model.SCANVI.from_scvi_model(
        scvi_model, 
        labels_key = training_label,
        unlabeled_category = "Unknown", 
        adata = ad
    )
    scanvi_model.train(
        max_epochs = max_epochs,
        plan_kwargs = {"lr" : lr}, 
        early_stopping = estop,
        shuffle_set_split = False
    )
    
    ad.obs[f"{model_key}_label"] = scanvi_model.predict(ad)
    ad.obsm[f"X_{model_key}"] = scanvi_model.get_latent_representation(ad)
    ad.layers[f"generative_{model_key}"] = scanvi_model.get_normalized_expression(ad, library_size=1e6)

    return ad, scanvi_model
        
def train_veloVI(
    ad,
    n_hidden = 256,
    n_latent = 64, 
    n_layers = 1, 
    max_epochs = 10000, 
    velovi_model = None,
    estop = ESTOP,
    model_key = 'velovi',
):
    scvi.external.VELOVI.setup_anndata(
        ad,
        spliced_layer="Ms", 
        unspliced_layer="Mu"
    )
    if velovi_model is None:
        velovi_model = scvi.external.VELOVI(
            ad,
            n_hidden = n_hidden,
            n_latent = n_latent,
            n_layers = n_layers,
            dropout_rate = 0.10,
        )
    velovi_model.train(
        max_epochs = max_epochs,
        plan_kwargs = {"lr" : 1e-3}, 
        early_stopping = estop,
        # batch_size = 1024
    )
    
    ad.obsm[f"X_{model_key}"] = velovi_model.get_latent_representation(ad)

    return ad, velovi_model

