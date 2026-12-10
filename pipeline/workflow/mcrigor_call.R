# Single-candidate IO/dispatch/export. Statistics remain in the unchanged caller.
io_sha <- function(path) digest::digest(file=path, algo='sha256')
io_json <- function(value, path) jsonlite::write_json(value,path,pretty=TRUE,auto_unbox=TRUE,null='null',digits=NA)
io_read <- function(path) jsonlite::read_json(path,simplifyVector=TRUE)
io_table <- function(path) read.delim(path,check.names=FALSE,colClasses='character',na.strings=NULL,stringsAsFactors=FALSE)

output_in_scope <- function(out,root) {
  any(vapply(c(root,file.path(dirname(root),'comparison')),function(base)
    startsWith(paste0(out,'/'),paste0(normalizePath(base,mustWork=FALSE),'/')),logical(1)))
}

load_context <- function(out, caller_script, require_current_caller=FALSE) {
  stopifnot(nzchar(Sys.getenv('SLURM_JOB_ID')),Sys.getenv('SLURM_NTASKS')=='1',
            as.integer(Sys.getenv('SLURM_CPUS_PER_TASK'))<=4L)
  out <- normalizePath(out,mustWork=TRUE); caller_script <- normalizePath(caller_script,mustWork=TRUE)
  root <- dirname(caller_script)
  stopifnot(output_in_scope(out,root))
  pilot <- file.path(dirname(root),'pilot_mcrigor')
  manifest <- io_read(file.path(out,'input_manifest.json'))
  stopifnot(manifest$status%in%c('single_candidate_input_prepared','candidate_reference_input_prepared'),!manifest$eligible_for_oca)
  if(require_current_caller) stopifnot(io_sha(caller_script)==manifest$caller_sha256)
  if(!is.null(manifest$authorized_output_root))
    stopifnot(startsWith(paste0(out,'/'),paste0(normalizePath(manifest$authorized_output_root),'/')))
  for (name in names(manifest$files_sha256))
    stopifnot(io_sha(file.path(out,name))==manifest$files_sha256[[name]])
  for (path in names(manifest$source_files_sha256))
    stopifnot(io_sha(path)==manifest$source_files_sha256[[path]])
  cfg <- io_read(file.path(out,'config_snapshot.json'))
  frozen <- io_read(file.path(pilot,'config.json'))
  stopifnot(io_sha(file.path(pilot,'config.json'))==manifest$frozen_config_sha256,
            io_sha(file.path(out,'config_snapshot.json'))==manifest$config_sha256,
            io_sha(file.path(pilot,'official_detect_call.R'))==manifest$helper_sha256,
            cfg$seed==142L,cfg$target%in%cfg$candidate_ids,length(cfg$candidate_ids)>0L,
            !anyDuplicated(cfg$candidate_ids),all(grepl('^[1-9][0-9]*$',cfg$candidate_ids)),
            identical(cfg$fields,'cell_type'),cfg$purity_metric=='cell_type_purity',
            cfg$summary_weight==0.5,as.character(packageVersion('mcRigor'))==cfg$package_version)
  for (key in c('package','package_version','source_commit','seed','detect_kwargs'))
    stopifnot(identical(cfg[[key]],frozen[[key]]))
  repo <- Sys.getenv('MCRIGOR_REPO',file.path(dirname(dirname(root)),'repositories/mcRigor'))
  stopifnot(system2('git',c('-C',shQuote(repo),'rev-parse HEAD'),stdout=TRUE)==cfg$source_commit,
            length(system2('git',c('-C',shQuote(repo),'status --porcelain'),stdout=TRUE))==0L)
  helper <- new.env(parent=globalenv())
  sys.source(file.path(pilot,'official_detect_call.R'),envir=helper)
  Sys.setenv(PILOT_MCRIGOR=pilot)
  list(out=out,script=caller_script,manifest=manifest,cfg=cfg,helper=helper)
}

create_bound_seurat_input <- function(counts, labels, out) {
  source_names <- rownames(counts)
  # SeuratObject's CheckFeaturesNames replaces these characters; bind that
  # documented storage conversion without merging genes or changing counts.
  expected <- gsub('|','-',gsub('_','-',source_names,fixed=TRUE),fixed=TRUE)
  stopifnot(!anyDuplicated(expected))
  obj <- Seurat::CreateSeuratObject(counts=counts,assay='RNA',meta.data=labels['cell_type'],min.cells=0,min.features=0)
  stored <- Seurat::GetAssayData(obj,assay='RNA',layer='counts')
  stopifnot(identical(rownames(obj),expected),identical(colnames(obj),colnames(counts)),
            identical(dim(stored),dim(counts)),identical(stored@x,counts@x),
            identical(stored@i,counts@i),identical(stored@p,counts@p))
  crosswalk <- data.frame(source_gene_id=source_names,evaluation_gene_id=rownames(obj),stringsAsFactors=FALSE)
  write.table(crosswalk,file.path(out,'gene_name_crosswalk.tsv'),sep='\t',quote=TRUE,row.names=FALSE)
  io_json(list(policy='official SeuratObject underscore/pipe to dash; reject collisions',
      n_genes=length(source_names),n_changed=sum(source_names!=rownames(obj)),counts_sparse_arrays_exact=TRUE,
      gene_name_crosswalk_sha256=io_sha(file.path(out,'gene_name_crosswalk.tsv'))),
      file.path(out,'gene_name_binding.json'))
  obj
}

load_evaluation_input <- function(ctx) {
  out <- ctx$out; m <- ctx$manifest
  genes <- readLines(m$genes_path); cells <- readLines(m$cells_path)
  stopifnot(length(genes)==m$n_genes,length(cells)==m$n_cells,!anyDuplicated(genes),!anyDuplicated(cells))
  counts <- methods::as(Matrix::readMM(m$counts_path),'CsparseMatrix')
  stopifnot(identical(dim(counts),c(length(genes),length(cells))),sum(counts)==m$total_counts,
            all(is.finite(counts@x)),all(counts@x>=0),all(counts@x==floor(counts@x)))
  dimnames(counts) <- list(genes,cells)
  membership <- io_table(file.path(out,'candidate_membership.tsv'))
  labels <- io_table(if(is.null(m$labels_path)) file.path(out,'source_labels.tsv') else m$labels_path)
  crosswalk <- io_table(file.path(out,'metacell_crosswalk.tsv'))
  stopifnot(identical(membership$source_cell_id,cells),identical(labels$source_cell_id,cells),
            identical(names(membership),c('source_cell_id',ctx$cfg$candidate_ids)),
            all(labels$donor_ID==m$donor_id),all(labels$sample_ID==m$sample_id),
            all(tolower(labels$cell_type_is_missing)%in%c('true','false')),
            setequal(unique(crosswalk$candidate_id),ctx$cfg$candidate_ids),!anyDuplicated(crosswalk$safe_metacell_id))
  identity <- if('candidate_metacell_id'%in%names(crosswalk)) crosswalk$candidate_metacell_id else crosswalk$global_metacell_id
  stopifnot(all(nzchar(identity)),!anyDuplicated(paste(crosswalk$candidate_id,identity,sep='\r')))
  rownames(membership) <- cells; membership$source_cell_id <- NULL
  for(cid in ctx$cfg$candidate_ids) membership[[cid]][membership[[cid]]==''] <- NA_character_
  ctx$helper$validate_official_membership_ids(membership)
  for(cid in ctx$cfg$candidate_ids) {
    sub <- crosswalk[crosswalk$candidate_id==cid,,drop=FALSE]; observed <- table(membership[[cid]])
    expected_unassigned <- if(is.null(m$n_unassigned_by_candidate)) m$n_unassigned else m$n_unassigned_by_candidate[[cid]]
    stopifnot(setequal(names(observed),sub$safe_metacell_id),
              all(as.numeric(observed[sub$safe_metacell_id])==as.numeric(sub$n_cells)),
              sum(is.na(membership[[cid]]))==expected_unassigned,
              sum(observed)+expected_unassigned==m$n_cells)
  }
  rownames(labels) <- cells
  labels$cell_type[tolower(labels$cell_type_is_missing)=='true'] <- NA_character_
  obj <- create_bound_seurat_input(counts,labels,out)
  list(obj=obj,membership=membership,crosswalk=crosswalk,labels=labels,source_gene_names=genes)
}

bind_official_call <- function(ctx, input) {
  args <- list(obj=input$obj,membership=input$membership,cfg=ctx$cfg,manifest=ctx$manifest,
               out=ctx$out,caller_script=ctx$script,target=ctx$cfg$target,fields=ctx$cfg$fields,purity_metric=ctx$cfg$purity_metric)
  stopifnot(identical(names(args),names(formals(ctx$helper$run_official_detect))))
  args
}

audit_features <- function(ctx,input) {
  # Same public preprocessing and dimension branch as the existing pilot adapter.
  # Called only for a real detect phase, never for synthetic interface checks.
  audit <- Seurat::NormalizeData(input$obj,verbose=FALSE)
  audit <- Seurat::FindVariableFeatures(audit,nfeatures=ctx$cfg$detect_kwargs$feature_use,verbose=FALSE)
  branch <- if(nrow(input$obj)>ncol(input$obj)) 'top_variable_genes' else 'all_genes'
  features <- if(branch=='top_variable_genes') Seurat::VariableFeatures(audit) else rownames(input$obj)
  if(!is.null(ctx$manifest$expected_feature_ids_path))
    stopifnot(identical(features,readLines(ctx$manifest$expected_feature_ids_path)))
  writeLines(features,file.path(ctx$out,'evaluation_feature_ids.txt'))
  source_features <- input$source_gene_names[match(features,rownames(input$obj))]
  stopifnot(!anyNA(source_features),length(source_features)==length(features))
  writeLines(source_features,file.path(ctx$out,'evaluation_feature_source_ids.txt'))
  data <- Seurat::GetAssayData(audit,layer='data')[features,,drop=FALSE]
  crosswalk <- input$crosswalk
  crosswalk$n_features_after_native_filter <- vapply(seq_len(nrow(crosswalk)),function(i) {
    selected <- which(input$membership[[crosswalk$candidate_id[i]]]==crosswalk$safe_metacell_id[i])
    sum(Matrix::rowSums(data[,selected,drop=FALSE]>0)>length(selected)*ctx$cfg$detect_kwargs$gene_filter)
  },numeric(1))
  crosswalk$feature_branch <- branch
  write.table(crosswalk,file.path(ctx$out,'evaluation_eligibility_audit.tsv'),sep='\t',quote=TRUE,row.names=FALSE)
  io_json(list(branch=branch,n_features=length(features),requested_feature_use=ctx$cfg$detect_kwargs$feature_use,
               feature_ids_sha256=io_sha(file.path(ctx$out,'evaluation_feature_ids.txt'))),file.path(ctx$out,'feature_branch.json'))
}

export_saved_result <- function(ctx, export_name='exports') {
  stopifnot(grepl('^[A-Za-z0-9][A-Za-z0-9_-]*$',export_name))
  checkpoint <- io_read(file.path(ctx$out,'native_checkpoint.json'))
  stopifnot(checkpoint$input_manifest_sha256==io_sha(file.path(ctx$out,'input_manifest.json')),
            checkpoint$native_result_sha256==io_sha(file.path(ctx$out,'native_result.rds')),
            identical(checkpoint$synthetic_fixture,isTRUE(ctx$manifest$synthetic_fixture)))
  result <- readRDS(file.path(ctx$out,'native_result.rds'))
  tab <- result$TabMC
  crosswalk <- io_table(file.path(ctx$out,'metacell_crosswalk.tsv'))
  stopifnot(is.data.frame(tab),is.data.frame(result$thre),!anyDuplicated(rownames(tab)),
            setequal(rownames(tab),crosswalk$safe_metacell_id),
            all(c('gamma','size','ZeroRate','mcRigor')%in%names(tab)))
  crosswalk <- crosswalk[match(rownames(tab),crosswalk$safe_metacell_id),,drop=FALSE]
  stopifnot(all(tab$gamma==as.numeric(crosswalk$candidate_id)),all(tab$size==as.numeric(crosswalk$n_cells)),
            all(abs(tab$ZeroRate-as.numeric(crosswalk$expected_ZeroRate_full_gene_axis))<1e-12))
  dest <- file.path(ctx$out,export_name)
  stopifnot(!file.exists(dest)); stopifnot(dir.create(dest))
  write.table(cbind(safe_metacell_id=rownames(tab),tab),file.path(dest,'native_TabMC.tsv'),sep='\t',quote=TRUE,row.names=FALSE)
  write.table(result$thre,file.path(dest,'native_thresholds.tsv'),sep='\t',quote=TRUE,row.names=FALSE)
  write.table(cbind(crosswalk,tab),file.path(dest,'metacell_native_join.tsv'),sep='\t',quote=TRUE,row.names=FALSE)
  assigned <- setNames(lapply(ctx$cfg$candidate_ids,function(cid) sum(tab$size[tab$gamma==as.numeric(cid)])),ctx$cfg$candidate_ids)
  unassigned <- lapply(assigned,function(n)ctx$manifest$n_cells-n)
  io_json(list(status='saved_native_output_exported',synthetic_fixture=isTRUE(ctx$manifest$synthetic_fixture),
               native_result_sha256=checkpoint$native_result_sha256,n_metacells=nrow(tab),
               n_input_cells=ctx$manifest$n_cells,n_assigned_by_candidate=assigned,n_unassigned_by_candidate=unassigned,
               n_assigned=if(length(assigned)==1L) assigned[[1]] else NULL,
               n_unassigned=if(length(unassigned)==1L) unassigned[[1]] else NULL,
               source_caller_sha256=ctx$manifest$caller_sha256,current_exporter_sha256=io_sha(ctx$script),
               native_labels_preserved=TRUE,thresholds_recomputed=FALSE,detect_rerun=FALSE,
               quality_summary_status='pending_evaluability_and_type_QC',eligible_for_oca=FALSE),file.path(dest,'output_connection.json'))
  invisible(dest)
}

run_phase <- function(phase,out,caller_script,export_name='exports') {
  stopifnot(phase%in%c('check','detect','export'))
  # Failure records belong only to this new bundle; never overwrite a prior failure.
  record_dir <- normalizePath(out,mustWork=TRUE)
  stopifnot(output_in_scope(record_dir,dirname(normalizePath(caller_script))))
  tryCatch({
    saved_native <- file.exists(file.path(out,'native_result.rds'))
    ctx <- load_context(out,caller_script,require_current_caller=phase=='detect' && !saved_native)
    if(phase=='export' || (phase=='detect' && file.exists(file.path(ctx$out,'native_result.rds')))) {
      return(export_saved_result(ctx,export_name))
    }
    input <- load_evaluation_input(ctx)
    call <- bind_official_call(ctx,input)
    if(phase=='check') {
      io_json(list(status='interface_checked_no_detect',target=ctx$cfg$target,candidate_ids=ctx$cfg$candidate_ids,
                   fields=ctx$cfg$fields,purity_metric=ctx$cfg$purity_metric,
                   seed=ctx$cfg$seed,detect_kwargs=ctx$cfg$detect_kwargs,helper_sha256=ctx$manifest$helper_sha256,
                   full_input_dimensions=dim(input$obj),
                   n_unassigned_by_candidate=lapply(input$membership,function(x)sum(is.na(x))),
                   n_unassigned=if(ncol(input$membership)==1L)sum(is.na(input$membership[[1]])) else NULL,
                   detect_called=FALSE,feature_preprocessing_called=FALSE,real_data_validated=FALSE,
                   synthetic_fixture=isTRUE(ctx$manifest$synthetic_fixture),eligible_for_oca=FALSE),file.path(ctx$out,'interface_check.json'))
      return(invisible(call))
    }
    stopifnot(!isTRUE(ctx$manifest$synthetic_fixture))
    audit_features(ctx,input)
    # The only statistical invocation is the original shared project caller.
    result <- do.call(ctx$helper$run_official_detect,call)
    io_json(list(native_result_sha256=io_sha(file.path(ctx$out,'native_result.rds')),
                 input_manifest_sha256=io_sha(file.path(ctx$out,'input_manifest.json')),
                 synthetic_fixture=FALSE),file.path(ctx$out,'native_checkpoint.json'))
    export_saved_result(ctx,export_name)
  },error=function(e) {
    stamp <- gsub('[^0-9]','',format(Sys.time(),'%Y%m%d%H%M%OS6'))
    io_json(list(status='failed',phase=phase,message=conditionMessage(e),eligible_for_oca=FALSE),
            file.path(record_dir,paste0('failure_',phase,'_',stamp,'.json')))
    stop(e)
  })
}

if(sys.nframe()==0L) {
  args <- commandArgs(trailingOnly=TRUE)
  stopifnot(length(args)%in%c(2L,3L))
  script <- sub('^--file=','',grep('^--file=',commandArgs(),value=TRUE))
  run_phase(args[1],args[2],script,if(length(args)==3L) args[3] else 'exports')
}
