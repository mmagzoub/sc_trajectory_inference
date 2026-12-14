# Single-cell Trajectory Inference
This repo contains Python code for pseudotime analysis and trajectory inference in single-cell. The multi-step algorithm can be broken down into the following steps, each with a corresponding jupyter notebook...
1. scvelo_feature_selection: denoising spliced and unspliced reads to improve RNA velocity measurments, then fitting scvelo to identify genes with velocity signals.
2. velovi_velocity_estimation: estimate RNA Velocity with veloVI.
3. cnmf_velocity_factorization: estimate cell-cell transition probabilities within each program across individual programs of genes with shared gene expression changes, identified using consensus non-negative matrix factorization, before aggregating signal across all genes.
4. trjectory_inference: use cell-transition probabilities and CellRank algorithm to identified cell-states and differentiation trajectories between them.
5. pseudotime_diffex: fit spline generalized linear models to detect differentially expressed genes across trajectories.