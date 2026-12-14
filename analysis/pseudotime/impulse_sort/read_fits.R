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
# pseudotime_dir <- file.path(analysis_dir, 'diffex_03202025')
# pseudotime_dir <- '/group/mouse_vc/analysis/032025/osteo_data/diffex'

# trajectory <- 'Ly6aMonocyteTOOsteoclast'
# trajectory <- 'M1likeMonocyteTOM1Macrophage'
# trajectory <- 'M0MacrophageTOM2Macrophage'
# trajectory <- 'M0MacrophageTOM1Macrophage'
# trajectory = 'SyntheticSMCTOOsteoblastlikeFC'

trajectory_dir <- file.path(pseudotime_dir, trajectory)

###################
# n_batches = 100
impulse_files <- tibble::tibble(job_id = seq(0, n_batches - 1)) %>%
  mutate(
    outfile_path = file.path(
      trajectory_dir, 
      paste0('impulse_fit_', job_id, '.RDS')
    ),
    outfile_exists = file.exists(outfile_path)
  ) %>%
  dplyr::filter(outfile_exists)

fitted_timecourses <- impulse_files %>%
  # read all impulse fits and merge results from all jobs 
  mutate(dat = purrr::map(outfile_path, readRDS)) %>%
  {do.call(bind_rows, .$dat)} %>%
  tidyr::nest(model_data = -model)  %>%
  # pull out the list of "best timecourses" within the impulse and sigmoid
  # sets and rbind results so each table contains all timecourses
  mutate(
    best_timecourse_list = purrr::map(
      model_data, 
      ~ .$best_timecourse_list %>% 
        purrr::transpose() %>% 
        purrr::map(bind_rows)
    )
  ) %>%
  # unnest the list so it turns into separate lists of parameters and loss tables
  tidyr::unnest_legacy(
    purrr::map(
      best_timecourse_list, 
    ~ tibble::as_tibble(purrr::map(., list))
    )
  )

map_gene_ids <- fitted_timecourses %>% 
  dplyr::select(model_data, model) %>% 
  tidyr::unnest(model_data) %>%
  tidyr::unnest(measurements) %>%
  dplyr::select(trajectory, tc_id, gene_id) %>%
  dplyr::distinct()
  
model_comparison <- fitted_timecourses %>%
  tidyr::unnest_legacy(loss) %>%
  # strongly bias towards sigmoids over impulses
  # replicates look super similar suggesting some shared non-bio variance
  impulse::impulse_sigmoid_comparison(fdr_cutoff = 1e-2)

format_parameters <- function(params, model_type){
  params %>%
    tidyr::pivot_wider(
      id_cols = c(tc_id, init_id),
      names_from = 'variable',
      values_from = 'value'
    ) %>%
    dplyr::mutate(best_model = model_type)
}

model_parameters <- dplyr::bind_rows(
  fitted_timecourses[[4]][[1]] %>%
    format_parameters(., 'impulse'),
  fitted_timecourses[[4]][[2]] %>% 
    format_parameters(., 'sigmoid'),
) %>%
  dplyr::semi_join(
    model_comparison, 
    by = c('tc_id', 'best_model')
  ) %>%
  dplyr::arrange(t_rise)

model_parameters <- model_parameters %>%
  dplyr::left_join(
    map_gene_ids,
    by = 'tc_id'
  ) %>%
  dplyr::select(
    mouse_gene = gene_id, 
    best_model, 
    v_inter, 
    t_rise, 
    rate, 
    v_final, 
    t_fall
    # tzero_offset
  )

model_parameters$v_inter <- as.numeric(model_parameters$v_inter)
model_parameters$t_rise <- as.numeric(model_parameters$t_rise)
model_parameters$rate <- as.numeric(model_parameters$rate)
model_parameters$v_final <- as.numeric(model_parameters$v_final)
model_parameters$t_fall <- as.numeric(model_parameters$t_fall)
# model_parameters$tzero_offset <- as.numeric(model_parameters$tzero_offset)

readr::write_csv(
  model_parameters,
  file = file.path(trajectory_dir, 'impulse.csv')
)

# TODO Map mouse gene_symbols to to human ensembl ids 
# fibroblast_orthologs <- readr::read_csv(
#   file.path(pseudotime_dir, 'computing_talk', 'Fibroblast_orthologs.csv')
# )
# 
# orthologs <- readr::read_tsv(
#   file.path(
#     '/home/mo/mouse_vc/vascular_cal/data/analysis_102023/pseudotime/computing_talk', 'mouse2human.txt'
#   )
# )

