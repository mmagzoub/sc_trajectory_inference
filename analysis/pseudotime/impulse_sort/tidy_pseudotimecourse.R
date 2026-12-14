library(dplyr)

option_list = list(
  optparse::make_option(c("-o", "--out"), type="character", default=NULL, help="location for outputs", metavar="character"),
  optparse::make_option(c("-t", "--trajectory"), type="character", default=NULL, help="location of fastqs results from genomics", metavar="character"),
  optparse::make_option(c("-n", "--n_jobs"), type="integer", default=NULL, help="slurm task", metavar="character")
)
opt_parser = optparse::OptionParser(option_list=option_list)
opt = optparse::parse_args(opt_parser)

pseudotime_dir <- opt$out
trajectory <- opt$trajectory
n_batches <- opt$n_jobs
# analysis_dir <- '/group/mouse_vc/analysis/112024/mdps'
# pseudotime_dir <- file.path(analysis_dir, 'pseudobulk_diffex2')
# pseudotime_dir <- file.path(analysis_dir, 'diffex_03202025')
# pseudotime_dir <- '/group/mouse_vc/analysis/032025/osteo_data/diffex'
# trajectory_names <- c(
#   'Ly6aMonocyteTOOsteoclast',
#   'M0MacrophageTOM1Macrophage',
#   'M0MacrophageTOM2Macrophage',
#   'M1likeMonocyteTOM1Macrophage'
# )
# n_batches = 100
# trajectory <- 'Ly6aMonocyteTOOsteoclast'
# trajectory = 'SyntheticSMCTOOsteoblastlikeFC'

trajectory_dir <- file.path(pseudotime_dir, trajectory)
############################

read_timecourse <- function(transition){
  out <- readr::read_csv(
    file = file.path(trajectory_dir, 'predicted_expression.csv')
    ) %>%
    dplyr::rename(gene_id = `Unnamed: 0`) %>%
    dplyr::mutate(trajectory = transition)
  out
}

timecourses <- read_timecourse(trajectory) %>%
  dplyr::bind_rows(.) %>%
  dplyr::mutate(tc_id = 1:n()) %>%
  tidyr::pivot_longer(
    cols = -c(gene_id, tc_id, trajectory), 
    names_to = 'time', 
    values_to = 'abundance',
    values_drop_na = TRUE
  ) %>%
  dplyr::mutate(
    time = stringr::str_replace(time, 'T', ''),
    time = as.numeric(time),
  ) 

diffex_curves <- timecourses %>%
  dplyr::select(gene_id, trajectory) %>%
  dplyr::distinct() %>%
  dplyr::mutate(job_id = 1:n() %% n_batches)
timecourses <- timecourses %>%
  dplyr::left_join(diffex_curves, by = c('gene_id', 'trajectory')) %>%
  tidyr::nest(measurements = -c(job_id, trajectory))

models <- list('model' = c('impulse', 'sigmoid')) %>% 
  tibble::as_tibble()
timecourses <- timecourses %>% 
  tidyr::crossing(models)

timecourses$measurements <- purrr::map(timecourses$measurements, as.data.frame)
saveRDS(timecourses, file = file.path(trajectory_dir, 'nested_dynamics.Rds'))
