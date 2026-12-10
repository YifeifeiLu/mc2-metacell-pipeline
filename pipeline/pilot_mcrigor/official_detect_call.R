# Shared project IO wrapper only; all statistics/thresholds belong to official mcRigor.
# The pre-extraction AD1 caller is archived in calibration/ad1_detect_before_helper.R.
validate_official_membership_ids <- function(membership) {
  seen <- character()
  for (i in seq_len(ncol(membership))) {
    # Temporary conversion only: retain caller values/classes and unassigned NA/"".
    values <- as.character(membership[,i,drop=TRUE])
    aliases <- unique(values[!is.na(values) & values!=''])
    if (any(!grepl('^[A-Za-z][A-Za-z0-9]*$',aliases))) {
      stop('Candidate column ',i,': caller must provide safe aliases matching ',
           '^[A-Za-z][A-Za-z0-9]*$ with a recorded crosswalk; no automatic renaming.',
           call.=FALSE)
    }
    if (length(intersect(seen,aliases))) {
      stop('Candidate column ',i,': safe aliases overlap another candidate; ',
           'caller must provide distinct safe aliases with a recorded crosswalk; ',
           'no automatic renaming.',call.=FALSE)
    }
    seen <- c(seen,aliases)
  }
  invisible(TRUE)
}

run_official_detect <- function(obj, membership, cfg, manifest, out, caller_script,
                                target, fields, purity_metric) {
  stopifnot(nzchar(Sys.getenv('SLURM_JOB_ID')),Sys.getenv('SLURM_NTASKS')=='1',
            !file.exists(file.path(out,'native_result.rds')),
            as.character(packageVersion('mcRigor'))==cfg$package_version)
  validate_official_membership_ids(membership)
  call_args <- c(list(obj_singlecell=obj,cell_membership=membership,tgamma=target,
                     fields=fields,pur_metric=purity_metric,
                     output_file=file.path(out,'native_TabMC_step.rds')),cfg$detect_kwargs)
  jsonlite::write_json(list(seed=cfg$seed,kwargs=call_args[!names(call_args)%in%c('obj_singlecell','cell_membership')],
     script_sha256=digest::digest(file=caller_script,algo='sha256'),
     helper_sha256=digest::digest(file=file.path(Sys.getenv('PILOT_MCRIGOR'),'official_detect_call.R'),algo='sha256'),
     config_sha256=manifest$config_sha256,raw_input_sha256=manifest$raw_input_sha256,
     slurm_job=Sys.getenv('SLURM_JOB_ID'),slurm_step=Sys.getenv('SLURM_STEP_ID'),
     versions=sapply(c('mcRigor','Seurat','SeuratObject','Matrix'),function(p)as.character(packageVersion(p)))),
     file.path(out,'effective_call_and_runtime.json'),pretty=TRUE,auto_unbox=TRUE,null='null',digits=NA)
  set.seed(cfg$seed); started <- proc.time()[['elapsed']]
  result <- tryCatch(do.call(mcRigor::mcRigor_DETECT,call_args),error=function(e) {
    jsonlite::write_json(list(status='official_function_failed',message=conditionMessage(e),
                             native_step_table_exists=file.exists(file.path(out,'native_TabMC_step.rds'))),
                        file.path(out,'failure.json'),pretty=TRUE,auto_unbox=TRUE)
    stop(e)
  })
  saveRDS(result,file.path(out,'native_result.rds'),compress=FALSE)
  saveRDS(result$TabMC,file.path(out,'native_TabMC.rds'))
  saveRDS(result$thre,file.path(out,'native_thresholds.rds'))
  jsonlite::write_json(list(status='official_function_completed_pending_summary',
      detect_elapsed_seconds=proc.time()[['elapsed']]-started,n_TabMC=nrow(result$TabMC),
      n_target_mc_res=length(result$mc_res),target_candidate_id=target,eligible_for_oca=FALSE),
      file.path(out,'native_completion.json'),pretty=TRUE,auto_unbox=TRUE)
  writeLines(capture.output(sessionInfo()),file.path(out,'R_sessionInfo.txt'))
  cat('Saved complete official result:',nrow(result$TabMC),'TabMC rows\n')
  invisible(result)
}
