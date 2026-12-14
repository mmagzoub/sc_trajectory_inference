#!/bin/bash

#SBATCH --job-name=impulses # job name
#SBATCH --ntasks=1 # number of nodes to allocate per job
#SBATCH --cpus-per-task=4 # cpus (threads) per task
#SBATCH --partition=standard # partition (queue) to use
#SBATCH --mem 4000 # request 4b RAM per node

# example use
# sbatch --array=0-50  ~/github_projects/vascular_calcification_sc/analysis/pseudotime/impulse_sort/launch_fits.sh

. /scratch3/mo/singlecell/sc_env/init_mamba.bashrc
micromamba activate impulse_env

srun Rscript ~/github_projects/vascular_calcification_sc/analysis/pseudotime/impulse_sort/fit_impulses.R job_id=${SLURM_ARRAY_TASK_ID}


