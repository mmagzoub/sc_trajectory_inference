library(impulse)
library(dplyr)

option_list = list(
  optparse::make_option(c("-o", "--out"), type="character", default=NULL, help="location for outputs", metavar="character"),
  optparse::make_option(c("-t", "--trajectory"), type="character", default=NULL, help="location of fastqs results from genomics", metavar="character"),
  optparse::make_option(c("-i", "--job_id"), type="integer", default=NULL, help="slurm task", metavar="character")
)
opt_parser = optparse::OptionParser(option_list=option_list)
opt = optparse::parse_args(opt_parser)

pseudotime_dir <- opt$out
trajectory <- opt$trajectory
job_id_value <- opt$job_id
# if (interactive()) {
#   job_id_value <- 1
# } else {
#   # read in command line arguments
#   args <- commandArgs()
#   job_id_value = as.numeric(unlist(strsplit(args[grep("job_id", args)], "="))[2])
#   # trajectory = unlist(strsplit(args[grep("trajectory", args)], "="))[2]
# }

print(paste("JOB ID: ", job_id_value, sep = ""))
print(sessionInfo())

# analysis_dir <- '/group/mouse_vc/analysis/112024/mdps'
# pseudotime_dir <- file.path(analysis_dir, 'pseudobulk_diffex2')
# pseudotime_dir <- file.path(analysis_dir, 'diffex_03202025')
# pseudotime_dir <- '/group/mouse_vc/analysis/032025/osteo_data/diffex'
# trajectory <- 'Ly6aMonocyteTOOsteoclast'
# trajectory <- 'M1likeMonocyteTOM1Macrophage'
# trajectory <- 'M0MacrophageTOM2Macrophage'
# trajectory <- 'M0MacrophageTOM1Macrophage'
# trajectory = 'SyntheticSMCTOOsteoblastlikeFC'
trajectory_dir <- file.path(pseudotime_dir, trajectory)

reticulate::use_condaenv("/scratch3/mo/singlecell/sc_env/micromamba/envs/impulse_env")

nested_dynamics <- readRDS(
  file.path(trajectory_dir, 'nested_dynamics.Rds')
  ) %>%
  dplyr::filter(job_id == job_id_value)

fitted_timecourses <- nested_dynamics %>%
  dplyr::mutate(timecourse_params = purrr::map2(
    measurements,
    model,
    estimate_timecourse_params_tf,
    n_initializations = 50,
    # max_n_initializations = 100,
    use_prior = TRUE,
    prior_pars = c(
      v_sd = 0.25, 
      rate_shape = 10, 
      rate_scale = 0.25, 
      time_shape = 10, 
      time_scale = .05
    ),
    # fit_intercept = TRUE,
    fit_intercept = FALSE,
    verbose = TRUE
  )) %>%
  mutate(
    best_timecourse_list = purrr::map(
      timecourse_params, 
      reduce_best_timecourse_params, 
      reduction_type = "loss-min"
    )
  )

saveRDS(
  fitted_timecourses, 
  file.path(trajectory_dir, paste0('impulse_fit_', job_id_value, '.RDS'))
  )

file_conn <- file(file.path(trajectory_dir, paste0('Done_', job_id_value, '.txt')), "w")
writeLines("done", file_conn)

