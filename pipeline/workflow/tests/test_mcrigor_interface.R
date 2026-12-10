# Tiny constructed objects and invented native-output fixtures, no DETECT.
args <- commandArgs(trailingOnly=TRUE); out <- normalizePath(args[1])
script <- sub('^--file=','',grep('^--file=',commandArgs(),value=TRUE))
caller <- file.path(dirname(dirname(normalizePath(script))),'mcrigor_call.R')
source(caller)
call <- run_phase('check',out,caller)
stopifnot(call$target=='1',call$fields=='cell_type',call$purity_metric=='cell_type_purity',
          identical(colnames(call$membership),'1'),is.na(call$membership[['1']][6]),
          identical(rownames(call$membership),c('00001','00002','NA','00004','00005','00006')),
          identical(as.character(call$obj$cell_type),c('001',NA,'NA','','Astrocyte','neuron')),
          call$cfg$seed==142,call$cfg$detect_kwargs$Nrep==50,
          !file.exists(file.path(out,'native_result.rds')),
          !file.exists(file.path(out,'evaluation_feature_ids.txt')))
ctx <- load_context(out,caller)
# Tests the real common guard without invoking the statistical caller.
bad <- call$membership; bad[['1']][1] <- 'unsafe::MC'
stopifnot(inherits(try(ctx$helper$validate_official_membership_ids(bad),silent=TRUE),'try-error'))
crosswalk <- io_table(file.path(out,'metacell_crosswalk.tsv'))
fixture <- list(TabMC=data.frame(gamma=c(1,1),size=c(2,3),ZeroRate=as.numeric(crosswalk$expected_ZeroRate_full_gene_axis),
    mcRigor=c('trustworthy','dubious'),T_org=c(1,2),TT_div=c(1,2),row.names=crosswalk$safe_metacell_id),
    thre=data.frame(size=c(2,3),thre=c(1.5,1.5)))
saveRDS(fixture,file.path(out,'native_result.rds'))
io_json(list(native_result_sha256=io_sha(file.path(out,'native_result.rds')),
             input_manifest_sha256=io_sha(file.path(out,'input_manifest.json')),synthetic_fixture=TRUE),file.path(out,'native_checkpoint.json'))
before <- io_sha(file.path(out,'native_result.rds'))
run_phase('export',out,caller)
# A detect request with an existing checkpoint takes export-only recovery.
run_phase('detect',out,caller,'exports_recovery')
stopifnot(io_sha(file.path(out,'native_result.rds'))==before,
          identical(readLines(file.path(out,'exports/native_TabMC.tsv')),readLines(file.path(out,'exports_recovery/native_TabMC.tsv'))),
          !file.exists(file.path(out,'effective_call_and_runtime.json')),
          !file.exists(file.path(out,'evaluation_feature_ids.txt')))
stopifnot(inherits(try(run_phase('export',out,caller),silent=TRUE),'try-error'))
stopifnot(length(list.files(out,pattern='^failure_export_'))==1L)
# Drift on a bound prepared table must fail before a statistical call.
cat('tamper\n',file=file.path(out,'cells.txt'),append=TRUE)
stopifnot(inherits(try(run_phase('check',out,caller),silent=TRUE),'try-error'),
          length(list.files(out,pattern='^failure_check_'))==1L)
io_json(list(status='synthetic_interface_checks_passed',detect_calls=0,feature_preprocessing_calls=0,
    fixed_call_binding=TRUE,numeric_ID_and_missing_semantics=TRUE,official_alias_guard_used=TRUE,
    native_output_fixture_only=TRUE,export_recovery=TRUE,failure_recorded=TRUE,
    helper_sha256=ctx$manifest$helper_sha256,versions=sapply(c('mcRigor','Seurat','SeuratObject','Matrix'),
    function(p)as.character(packageVersion(p))),eligible_for_oca=FALSE),file.path(out,'synthetic_R_checks.json'))
cat('Synthetic R interface, saved-output recovery and rejection checks passed; DETECT calls: 0\n')
