"""Canonical project metadata export; saved TSV strings are the preservation unit.

Adapted from the independently validated organization pilot. No construction,
expression inference, count recomputation, or matrix copies occur here.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from urllib.parse import quote
import pandas as pd

LEVEL_FIELDS = {
    'study': ['dataset_id','project_code','project_code_c','reference'],
    'donor': ['donor_ID','donor_age','donor_gender','donor_status','sex','PMI','Braak','APOE','CERAD','MMSE','CDR'],
    'sample': ['sample_ID','sample','sample_status','sample_status_c','disease','region','region_c','subregion',
               'seq_method','seq_tech','suspension_type','tissue','tissue_general','organ','species','Brodmann_area']}
UNKNOWN = {'','unknown','unclassified','na','nan','none','null','not available'}


def read_strings(path):
    return pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def diagnosis_fields(source, normalized_diagnosis, *, original_column='disease',
                     original_field_present=True, diagnosis_origin='source_obs_disease',
                     evidence_path='', evidence_sha256='', evidence_manifest_sha256=''):
    """Self-contained MC metadata; absence, null and empty are distinct states."""
    def observed(column, present):
        require((column in source)==present, 'diagnosis source presence disagrees with preserved fields')
        if not present:
            return '', 'absent_column', '[]'
        values=[]
        for value in source[column].astype(object):
            value=None if pd.isna(value) else value
            require(value is None or isinstance(value,str), 'diagnosis source values must retain string/null semantics')
            if value not in values: values.append(value)
        require(values, 'empty source metadata')
        state=('mixed_source_values' if len(values)!=1 else 'null' if values[0] is None else
               'empty_string' if values[0]=='' else 'observed')
        return (values[0] if state in ['observed','empty_string'] else ''),state,json.dumps(values,ensure_ascii=False)
    value,state,values=observed(original_column,original_field_present)
    require(isinstance(normalized_diagnosis,str) and normalized_diagnosis!='','normalized diagnosis missing')
    fields={'disease_original':value,'disease_original_field_present':bool(original_field_present),
        'disease_original_value_status':state,'disease_original_values_json':values,
        'disease_normalized':normalized_diagnosis,'disease_normalized_origin':diagnosis_origin,
        'disease_evidence_path':str(evidence_path),'disease_evidence_sha256':evidence_sha256,
        'disease_evidence_manifest_sha256':evidence_manifest_sha256}
    for column in ['donor_status','sample_status']:
        original,status,observed_values=observed(column,column in source)
        fields[column+'_original']=original
        fields[column+'_original_value_status']=status
        fields[column+'_original_values_json']=observed_values
    return fields


def diagnosis_metadata(source, config, group, input_dir):
    """Resolve already-verified input provenance; never infer a diagnosis."""
    path=Path(input_dir)/'input_manifest.json'
    manifest=json.loads(path.read_text()) if path.exists() else {}
    identity=manifest.get('primary_identity',{})
    options={}
    if 'source_adapter' in config:
        provenance_path=Path(input_dir)/'normalization_provenance.json'
        require(sha(provenance_path)==manifest['normalization_provenance_sha256'],'diagnosis normalization provenance changed')
        provenance=json.loads(provenance_path.read_text())['normalization']['disease']
        binding=manifest['source_binding']
        require(sha(binding['selection_manifest_path'])==binding['selection_manifest_sha256'],'diagnosis evidence manifest changed')
        selection=json.loads(Path(binding['selection_manifest_path']).read_text())
        policy=config['source_adapter'].get('diagnosis_provenance',{})
        if 'evidence_table' in policy:
            record=selection['tables'][policy['evidence_table']]
            evidence=record['path'];matches=[record]
        else:
            evidence=identity['official_evidence_path']
            matches=[record for record in selection['evidence'] if record['path']==evidence]
        require(len(matches)==1 and sha(evidence)==matches[0]['sha256'],'official diagnosis evidence changed')
        options=dict(original_column='source_original__disease',original_field_present=provenance['source_present'],
            diagnosis_origin=policy.get('origin','GEO_GSM_official_diagnosis'),evidence_path=evidence,
            evidence_sha256=matches[0]['sha256'],evidence_manifest_sha256=binding['selection_manifest_sha256'])
    elif identity:
        options=dict(evidence_path=identity.get('primary_metadata_path',''),evidence_sha256=identity.get('sha256',''))
    fields=diagnosis_fields(source,config['donors'][group]['disease'],**options)
    for output_field,input_field in config.get('source_adapter',{}).get('diagnosis_provenance',{}).get('clinical_fields',{}).items():
        require(input_field in source and source[input_field].nunique(dropna=False)==1,'Published clinical field missing or mixed')
        value=source[input_field].iloc[0]
        fields[output_field]=bool(value) if isinstance(value,(bool,)) or type(value).__name__=='bool_' else str(value)
    return fields


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_version(path):
    """Local immutable-version guard; ctime catches same-size/mtime replacements."""
    stat=Path(path).stat()
    return {name:getattr(stat,name) for name in ['st_size','st_mtime_ns','st_ctime_ns','st_ino','st_dev']}


def verify_expression_bindings(binding):
    require(binding.get('schema_version')==1, 'expression binding missing/old schema; use a new output directory')
    for path,digest in binding['manifest_sha256'].items():
        require(Path(path).is_file() and sha(path)==digest, 'expression source manifest version changed')
    for path,record in binding['files'].items():
        require(Path(path).is_file() and file_version(path)==record['stat'], 'expression/input/native file version changed')


def bind_expression_references(expression, source, run, project, meta, method):
    """Pin metadata references, existing manifest evidence and axes; never read X.

    SHA reads serialized file bytes once. Retries use strict local stat versions
    and small manifest hashes. A first-use snapshot without a prior digest is
    explicitly not retrospective proof of historical count correctness.
    """
    import h5py
    generation_manifests=[p for p in [run/'result_summary.json',project/'result_summary.json',
        run/'checkpoint_manifest.json',run/'official_summary.json'] if p.is_file()]
    require(generation_manifests,'expression generation/validation manifest missing')
    # Input preparation/transfer alone does not establish any generated output.
    manifest_paths=generation_manifests+[p for p in [run/'transfer_manifest.json',
        source.parent/'input_manifest.json'] if p.is_file()]
    manifest_hashes={str(p):sha(p) for p in manifest_paths}
    manifests={str(p):json.loads(p.read_text()) for p in manifest_paths}
    files={}
    expected={}
    for path,record in manifests.items():
        for key,target in [('output_h5ad_sha256',project/'full_gene_raw_sums.h5ad'),
                           ('official_native_sha256',run/'official_native_metacells.h5ad'),
                           ('official_cell_assignments_sha256',run/'official_cell_assignments.h5ad'),
                           ('native_checkpoint_sha256',run/'native_result.rds'),
                           ('raw_input_sha256',source.parent/'full_gene_raw_input.h5ad')]:
            if key in record:
                previous=expected.setdefault(str(target),record[key])
                require(previous==record[key],'expression manifests disagree on expected file digest')
    def snapshot(path):
        path=Path(path).resolve(); key=str(path)
        if key not in files:
            require(path.is_file(),'expression/input/native reference missing')
            before=file_version(path); digest=sha(path)
            require(file_version(path)==before,'expression file changed during digest check')
            if key in expected:
                require(digest==expected[key],'expression file digest disagrees with saved manifest')
            files[key]={'sha256':digest,'stat':before,
                'digest_evidence':'matches_saved_manifest' if key in expected else 'current_file_snapshot_only',
                'historical_numeric_validation':'not re-established by this binding; reuse only separately saved checks'}
        return files[key]
    def axes(path):
        snapshot(path)
        with h5py.File(path,'r') as handle:
            values=[]
            for name in ['obs','var']:
                group=handle[name]; dataset=group[group.attrs['_index']]
                axis=[v.decode() if isinstance(v,bytes) else str(v) for v in dataset[:]]
                require(len(axis)==len(set(axis)) and all(axis),'expression axis missing or duplicated')
                values.append(axis)
        record=files[str(Path(path).resolve())]
        record['axis_sha256']={name:hashlib.sha256(json.dumps(axis,ensure_ascii=False).encode()).hexdigest()
                               for name,axis in zip(['obs','var'],values)}
        return values
    source_matrix=source.parent/'full_gene_raw_input.h5ad'
    source_rows,source_genes=axes(source_matrix)
    require(source_rows==read_strings(source).source_cell_id.tolist(),'expression source cell axis differs from prepared metadata')
    for entry in expression:
        path=Path(entry['matrix'])
        rows,genes=axes(path)
        native=path==run/'official_native_metacells.h5ad'
        require(rows==meta['native_metacell_name' if native else 'global_metacell_id'].tolist(),'expression row axis differs from metacell metadata')
        if native:
            require(set(genes)<=set(source_genes),'expression construction gene axis is not a subset of original genes')
        else:
            require(genes==source_genes,'expression full gene axis differs from original genes')
        with h5py.File(path,'r') as handle:
            require(entry['expression'] in handle,'expression layer missing')
        entry['version_binding_path']=str(path)
        entry['file_sha256']=files[str(path)]['sha256']
        entry['axis_sha256']=files[str(path)]['axis_sha256']
        entry['digest_evidence']=files[str(path)]['digest_evidence']
    # Bind an existing native checkpoint too: reuse must not follow a replacement.
    for path in expected:
        snapshot(path)
    if method=='SuperCell':
        snapshot(run/'native_membership.tsv')
    binding={'schema_version':1,'manifest_sha256':manifest_hashes,'files':files,
        'scope':'serialized file version and axes; no count values recomputed or historical certification invented',
        'retry_policy':'strict local stat equality plus manifest SHA256; changed versions require a new output directory'}
    verify_expression_bindings(binding)
    return binding


def validate_membership(original, members, meta):
    """Validate preserved source values and hard membership; return distinct weights."""
    require(not members.audit_global_cell_id.duplicated().any(), 'duplicate membership cell ID')
    require(members.audit_global_cell_id.tolist()==original.audit_global_cell_id.tolist(), 'membership cell IDs/order differ')
    require(set(original.columns)<=set(members.columns), 'membership metadata fields missing')
    require(original.equals(members[original.columns]), 'membership metadata differs from original TSV strings')
    require(meta.global_metacell_id.ne('').all() and meta.global_metacell_id.is_unique, 'duplicate or missing metacell ID')
    require(meta.native_metacell_index.is_unique and meta.native_metacell_name.is_unique, 'duplicate native metacell ID')
    require(meta[['native_metacell_index','native_metacell_name']].ne('').all().all(), 'missing native metacell ID')
    assigned=members.global_metacell_id.ne('')
    require(members.loc[assigned,'assignment_status'].eq('assigned').all(), 'assignment status conflicts with metacell ID')
    require(not members.loc[~assigned,'assignment_status'].eq('assigned').any(), 'missing metacell for assigned cell')
    require(set(members.loc[assigned,'global_metacell_id'])==set(meta.global_metacell_id), 'metacell membership keys differ')
    sizes=members.loc[assigned].groupby('global_metacell_id').size()
    require(sizes.reindex(meta.global_metacell_id).tolist()==pd.to_numeric(meta.n_cells).tolist(), 'member counts differ')
    lookup=meta.set_index('global_metacell_id')
    for column in ['native_metacell_index','native_metacell_name']:
        require(members.loc[assigned,column].tolist()==lookup.loc[members.loc[assigned,'global_metacell_id'],column].tolist(), 'native ID mapping differs')
    for column in ['donor_ID','sample_ID']:
        if column in original and column in meta:
            require(members.loc[assigned,column].tolist()==lookup.loc[members.loc[assigned,'global_metacell_id'],column].tolist(), 'metacell boundary metadata differs')
    mapping=members[['audit_global_cell_id','global_metacell_id','native_metacell_index','native_metacell_name','assignment_status']].rename(
        columns={'audit_global_cell_id':'cell_id','global_metacell_id':'meta_cell_id'}).copy()
    mapping['aggregation_weight']=assigned.astype(int)
    mapping['sampling_weight']=pd.Series([None]*len(mapping),dtype='Float64')
    mapping['sampling_weight_status']='unknown; sampling probabilities not recorded'
    mapping['pool_id']=members.global_metacell_id.map(lookup.pool_id).fillna('')
    return mapping


def export_metadata(source, output, *, study_id, run=None, method=None, project=None):
    source=Path(source).resolve(); output=Path(output).resolve()
    input_paths=[source]
    if run is not None:
        run=Path(run).resolve(); project=Path(project).resolve() if project else run/'project_exports'
        input_paths.extend([project/'membership_and_cell_metadata.tsv',project/'metacell_metadata_qc.tsv',
                            run/'config_snapshot.json',run/'effective_arguments.json'])
    inputs={str(p):sha(p) for p in input_paths}
    if output.exists():
        record=output/'validation.json'
        require(record.is_file(),'existing export is incomplete; use a new output directory')
        saved=json.loads(record.read_text())
        require(saved.get('input_sha256')==inputs and saved.get('script_sha256')==sha(__file__)
                and saved.get('study_id')==study_id and saved.get('method')==method,
                'existing export inputs or implementation differ; use a new output directory')
        require(all((output/name).is_file() and sha(output/name)==digest for name,digest in saved['output_sha256'].items()),
                'existing export output changed; use a new output directory')
        if run is not None:
            verify_expression_bindings(saved.get('expression_bindings',{}))
        return saved
    original=read_strings(source)
    required=['audit_global_cell_id','source_cell_id','audit_source_file','audit_source_row']
    require(set(required)<=set(original), 'required cell provenance fields missing')
    require(len(original)>0, 'empty cell metadata')
    require(original[required].ne('').all().all(), 'missing cell ID or provenance')
    require(original.audit_global_cell_id.is_unique, 'duplicate global cell ID')
    require(not original.duplicated(['audit_source_file','source_cell_id']).any(), 'duplicate source cell ID')
    require(not original.duplicated(['audit_source_file','audit_source_row']).any(), 'duplicate source cell row')
    require(study_id.strip().casefold() not in UNKNOWN, 'study identity must be explicit')
    if 'dataset_id' in original:
        require(original.dataset_id.eq(study_id).all(), 'study differs from source dataset_id; explicit mapping needed')
    cells=original[required].rename(columns=dict(zip(required,['cell_id','source_cell_id','source_file','source_row']))).copy()
    cells['study_id']=study_id
    for field,key,parent in [('donor_ID','donor_key','study_id'),('sample_ID','sample_key','donor_key')]:
        values=original[field] if field in original else pd.Series(['']*len(original))
        known=~values.str.casefold().str.strip().isin(UNKNOWN)
        cells[key]=[f'{p}::{quote(v, safe="")}' if k else f'{p}::__unknown_cell__::{quote(c, safe="")}'
                    for p,v,k,c in zip(cells[parent],values,known,cells.cell_id)]
        cells[key.replace('_key','_identity_status')]=known.map({True:'source_identity_present_not_independently_verified',False:'unknown_isolated'})
    cells['original_metadata_json']=[json.dumps(row,ensure_ascii=False) for row in original.to_dict('records')]
    entities=[]
    for level,fields in LEVEL_FIELDS.items():
        key={'study':'study_id','donor':'donor_key','sample':'sample_key'}[level]
        for entity_key,indices in cells.groupby(key,sort=False).groups.items():
            group=original.loc[indices]; metadata={}; conflicts={}
            for field in fields:
                if field not in group: continue
                values=group[field].unique().tolist()
                if len(values)==1: metadata[field]=values[0]
                else: conflicts[field]=values
            entities.append({'level':level,'key':entity_key,'original_metadata':metadata,'conflicts':conflicts,
                'missing_fields':[field for field in fields if field not in group], 'source':str(source),
                'conflict_action':'retain every original value at cell level; never select mode'})
    annotations=[]; catalog=[]
    columns=[c for c in original if c=='cell_type' or c.startswith('Siletti_')]
    for column in columns:
        aid='upstream:'+column
        role='cell_type_reference' if study_id=='GSE157827' or column.startswith('Siletti_') else 'unresolved_source_label'
        catalog.append({'annotation_id':aid,'role':role,'source_column':column,
            'method_name':column if column!='cell_type' else 'upstream assignment rule not established',
            'reference':'upstream delivered annotation; exact reference/model not established',
            'method_version':None,'reference_version':None,'confidence_field':None,
            'missing_provenance_reason':'not recorded in cached metadata; do not infer from column name',
            'level':'subtype' if column.endswith('_L2') else 'source label level',
            'source':str(source),'availability':'present'})
        annotations.append(pd.DataFrame({'cell_id':cells.cell_id,'annotation_id':aid,'label':original[column]}))
    for role in ['cell_type_study','cell_type_cluster']:
        catalog.append({'annotation_id':role,'role':role,'availability':'not_available_in_this_input',
                        'method_version':None,'reference_version':None,'confidence_field':None,
                        'missing_provenance_reason':'no confirmed original-author/project-cluster column mapping supplied'})
    annotation_table=pd.concat(annotations,ignore_index=True) if annotations else pd.DataFrame(columns=['cell_id','annotation_id','label'])
    mapping=None; meta=None; expression=[]; construction={}; expression_bindings=None
    if run is not None:
        require(method in ['MC2','SuperCell'], 'method must be MC2 or SuperCell')
        run=Path(run).resolve(); project=Path(project).resolve() if project else run/'project_exports'
        members=read_strings(project/'membership_and_cell_metadata.tsv'); meta=read_strings(project/'metacell_metadata_qc.tsv')
        mapping=validate_membership(original,members,meta)
        mapping['method']=method; meta['method']=method
        # Unassigned cells keep their actual source pool without pretending to be a metacell.
        pools=original.apply(lambda row: f"{study_id}::{row.get('donor_ID','')}::{row.get('sample_ID','')}",axis=1)
        mapping.loc[mapping.meta_cell_id.eq(''),'pool_id']=pools[mapping.meta_cell_id.eq('')]
        config=run/'config_snapshot.json'; effective=run/'effective_arguments.json'
        construction={'config':json.loads(config.read_text()),'effective_arguments':json.loads(effective.read_text()),
            'config_path':str(config),'config_sha256':sha(config),'effective_arguments_path':str(effective),
            'effective_arguments_sha256':sha(effective),'input_group_cells':len(original),
            'unified_distance_threshold':None,'distance_threshold_status':'not defined by this adapter; use official effective arguments',
            'minimum_size_semantics':'package-specific; not stratum abundance or input-group size'}
        matrix=project/'full_gene_raw_sums.h5ad'
        require(matrix.is_file(),'expression reference missing')
        expression=[{'method':method,'matrix':str(matrix),'expression':'X','row_key':'obs_names = global_metacell_id',
            'gene_axis':'var_names; full original genes','semantics':'raw count sums; assigned aggregation weight 1',
            'validation':'reuse saved counts checks; metadata integration does not recompute matrix'}]
        if method=='MC2':
            native=run/'official_native_metacells.h5ad'; require(native.is_file(),'native expression reference missing')
            expression.append({'method':method,'matrix':str(native),'expression':'X','row_key':'native_metacell_name',
                'gene_axis':'var_names; construction genes','semantics':'official weighted geometric-mean gene fractions'})
        else:
            expression.append({'method':method,'matrix':str(matrix),'expression':'layers/mean_log_normalized',
                'row_key':'obs_names = global_metacell_id','gene_axis':'var_names; full original genes',
                'semantics':'official average of per-cell Seurat LogNormalize, scale.factor=10000; natural log1p'})
        expression_bindings=bind_expression_references(expression,source,run,project,meta,method)
    # No partial outputs when contract validation fails. Existing outputs are never overwritten.
    output.mkdir(parents=True,exist_ok=False)
    cells.to_csv(output/'cells.tsv',sep='\t',index=False)
    annotation_table.to_csv(output/'annotations.tsv',sep='\t',index=False)
    write_json(output/'entities.json',entities); write_json(output/'annotation_catalog.json',catalog)
    write_json(output/'expression_index.json',expression)
    write_json(output/'construction_record.json',construction)
    if mapping is not None:
        mapping.to_csv(output/'membership.tsv',sep='\t',index=False)
        meta.to_csv(output/'metacells.tsv',sep='\t',index=False)
    strata_columns=[c for c in ['donor_key','sample_key']]
    strata=cells[strata_columns].copy()
    for c in ['tissue','cell_type','disease']:
        strata[c]=original[c] if c in original else ''
    strata=strata.groupby(list(strata.columns),sort=False,dropna=False).size().reset_index(name='n_original_cells')
    strata['example_n_lt30']=strata.n_original_cells<30
    strata['threshold_status']='illustrative abundance only; no filtering or minimum MC size rule'
    strata.to_csv(output/'observed_strata.tsv',sep='\t',index=False)
    recovered=pd.DataFrame(read_strings(output/'cells.tsv').original_metadata_json.map(json.loads).tolist())
    require(recovered[original.columns].equals(original),'original metadata string roundtrip failed')
    loaded_annotations=read_strings(output/'annotations.tsv')
    for column in columns:
        require(loaded_annotations.loc[loaded_annotations.annotation_id.eq('upstream:'+column),'label'].tolist()==original[column].tolist(), 'annotation roundtrip failed')
    qc={'metadata_expression_conflict_threshold':None,'status':'not_evaluable_no_validated_threshold',
        'action':'no original metadata or label reassignment',
        'sex_RNA_evidence':'See independent review organization_pilot/sex_rna_evidence.tsv; RNA proxy is not DNA/karyotype validation',
        'entity_conflicts':[{'level':e['level'],'key':e['key'],'fields':e['conflicts']} for e in entities if e['conflicts']]}
    write_json(output/'metadata_qc.json',qc)
    result={'status':'passed','cells':len(original),'original_columns_preserved':len(original.columns),
        'annotation_systems_present':len(columns),'annotation_rows':len(annotation_table),
        'metacells':0 if meta is None else len(meta),'membership_rows':0 if mapping is None else len(mapping),
        'all_original_metadata_roundtrip_exact':True,'preservation_unit':'cached TSV string values; original H5AD dtypes not reconstructed',
        'source':str(source),'source_sha256':sha(source),'script_sha256':sha(__file__),
        'host':platform.node(),'slurm_job_id':os.getenv('SLURM_JOB_ID'),'new_annotation_package_run':False,
        'production_construction_rerun':False,'study_id':study_id,'method':method,'input_sha256':inputs,
        'expression_bindings':expression_bindings,
        'output_sha256':{p.name:sha(p) for p in output.iterdir() if p.is_file()}}
    write_json(output/'validation.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path); parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--study-id',required=True); parser.add_argument('--run',type=Path)
    parser.add_argument('--method',choices=['MC2','SuperCell']); args=parser.parse_args()
    require(bool(os.getenv('SLURM_JOB_ID')) and os.getenv('SLURM_NTASKS')=='1','Run metadata exports in one Slurm task')
    print(json.dumps(export_metadata(args.source,args.output,study_id=args.study_id,run=args.run,method=args.method),indent=2))
