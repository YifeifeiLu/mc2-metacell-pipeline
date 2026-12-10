"""Normalize approved complete H5AD/CSR groups; reuse the existing MC2 IO guards."""
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
import anndata as ad
import h5py
import numpy as np
import pandas as pd


def verified_table(manifest, name, adapter, **kwargs):
    record = manifest["tables"][name]
    assert adapter.sha(record["path"]) == record["sha256"], f"Bound table drift: {name}"
    return pd.read_csv(record["path"], sep="\t", dtype=str, keep_default_na=False, **kwargs)


def bound_record(manifest, key, adapter):
    record=manifest[key]
    assert adapter.sha(record['path'])==record['sha256'], f'Bound evidence drift: {key}'
    return record


def gene_axis_record(source, options):
    axis_options=options.get('gene_axis',{})
    if 'record_field' in axis_options:
        return source[axis_options['record_field']]
    return {'path':source['gene_axis_path'],'sha256':source['gene_axis_sha256']}


def prepare_selected_h5ad(config, group, output, adapter):
    options = config["source_adapter"]
    if options["format"] == "census_partition_rows_v1":  # split-partition layout adapter
        import importlib.util
        spec = importlib.util.spec_from_file_location("census_partition_input", Path(__file__).with_name("census_partition_input.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.prepare_census_partition_rows(config, group, output, adapter)
    if options["format"] == "bca_sidecar_rows_v1":  # user 2026-11-10: BrainCellAtlas via the verified correction table
        import importlib.util
        spec = importlib.util.spec_from_file_location("bca_sidecar_input", Path(__file__).with_name("bca_sidecar_input.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.prepare_bca_sidecar_rows(config, group, output, adapter)
    assert options["format"] == "selected_h5ad_csr_v1"
    assert options["qc_policy"] in ("retain_bound_source_flags","preserve_bound_absence")
    state = adapter.runtime(config)
    binding = adapter.validate_source_binding(options["source_binding"])
    manifest = json.loads(Path(binding["selection_manifest_path"]).read_text())
    assert manifest["status"] == "ready_for_preparation" and not manifest.get("blocking_issues", [])
    selected = [g for g in manifest["selected_groups"] if g["group_id"] == group and g["study_id"] == config["study"]]
    assert len(selected) == 1, "Group not in approved manifest"
    selected = selected[0]
    cfg_group = config["donors"][group]
    assert cfg_group["donor_ID"] == selected["donor_id"] and cfg_group["sample_ID"] == selected["sample_id"]
    assert cfg_group["disease"] == selected["official_diagnosis"], "Normalized diagnosis lacks exact approved evidence"
    selectors = options["selectors"]
    assert options["source_donor_field"] in selectors and options["source_sample_field"] in selectors, "Missing donor/sample selector"
    table = verified_table(manifest, "selected_cells.tsv", adapter)
    assert not table.duplicated(["source_path", "source_row_index"]).any()
    assert not table.duplicated(["source_path", "source_cell_id"]).any()
    table = table.loc[table.group_id == group].copy()
    assert len(table) == cfg_group["expected_cells"] == selected["expected_n_cells"], "Selected member count differs"
    # This adapter handles a complete sample in one source file. A new format
    # adapter is required for a split sample; never silently concatenate axes.
    assert table.source_path.nunique() == 1 and table.source_path.iloc[0] == selected["source_path"]
    path = Path(table.source_path.iloc[0])
    sources = [s for s in manifest["source_files"] if Path(s["realpath"]).resolve() == path.resolve()]
    assert len(sources) == 1
    source = sources[0]
    before = adapter.file_stat(path)
    for key in ("realpath", "size_bytes", "mtime_ns", "inode"):
        assert before[key] == source[key], f"Source version drift: {key}"
    assert table.source_row_index.str.fullmatch(r"0|[1-9][0-9]*").all()
    rows = table.source_row_index.astype(np.int64).to_numpy()
    assert np.all(np.diff(rows) > 0)
    known_qc=options['qc_policy']=='retain_bound_source_flags'
    qc_columns=['group_id','source_row_index','cell_ID']+(['predicted_doublet'] if known_qc else [])
    frozen_qc=verified_table(manifest,'selected_cell_metadata.tsv.gz',adapter,usecols=qc_columns)
    frozen_qc=frozen_qc.loc[frozen_qc.group_id==group]
    assert frozen_qc.source_row_index.tolist()==table.source_row_index.tolist()
    assert frozen_qc.cell_ID.tolist()==table.source_cell_id.tolist()
    expected_flags=None
    if known_qc:
        assert frozen_qc.predicted_doublet.isin(['True','False']).all(),'Unresolved source QC flag'
        expected_flags=frozen_qc.predicted_doublet.eq('True').to_numpy()
        assert int(expected_flags.sum())==manifest['existing_qc_flags']['groups'].get(group,0)
    else:
        absent=verified_table(manifest,'selected_group_qc.tsv',adapter)
        absent=absent.loc[absent.group_id==group]
        assert len(absent)==1 and absent.predicted_doublet_field_present.eq('False').all(),'Bound QC absence missing'
        assert 'predicted_doublet' in source['qc_absent'],'QC absence lacks source evidence'
    with h5py.File(path, "r") as f:
        source_obs = adapter.dataframe(f["obs"])
        var = adapter.dataframe(f["var"])
        assert len(source_obs) == source["n_obs"] and len(var) == source["n_vars"]
        mask = np.ones(len(source_obs), dtype=bool)
        for field, evidence_field in selectors.items():
            assert field in source_obs and evidence_field in selected, f"Missing selector evidence: {field}"
            assert isinstance(selected[evidence_field], str) and selected[evidence_field]
            mask &= source_obs[field].eq(selected[evidence_field]).fillna(False).to_numpy()
        assert np.array_equal(np.flatnonzero(mask), rows), "Selected members are not the complete legal group"
        obs = source_obs.iloc[rows].copy()
        assert obs.index.is_unique and obs.index.tolist() == table.source_cell_id.tolist()
        if "cell_ID" in obs:
            assert obs.cell_ID.tolist() == obs.index.tolist()
        original_fields = obs.columns.tolist()
        for dest, original in options["field_aliases"].items():
            assert original in obs, f"Missing explicit source field {original}"
            if dest != original:
                assert dest not in obs, f"Ambiguous source alias {dest}"
                obs[dest] = obs[original].copy()
        if known_qc:
            assert obs.predicted_doublet.map(lambda v: isinstance(v,(bool,np.bool_))).all(),'QC flags must be known boolean values'
            assert np.array_equal(obs.predicted_doublet.to_numpy(),expected_flags),'Bound QC vector changed'
        else:
            assert all(field not in obs for field in source['qc_absent']),'Declared absent QC field is present'
        counts_location = selected["counts_location"]
        assert counts_location == source["counts_location"] == config["counts_input"]
        counts = adapter.check_counts(adapter.read_count_rows(f[counts_location], rows))
        totals = np.asarray(counts.sum(axis=1)).ravel()
        depth_policy=options.get('count_depth_policy',{})
        assert options['total_count_columns'] or depth_policy.get('mode') in ('earlier_full_axis','current_axis_sum_only'),'No explicit row-total semantics'
        for column in options["total_count_columns"]:
            assert column in obs, f"Required row-total field missing: {column}"
            assert np.array_equal(totals, obs[column].to_numpy()), f"Full selected counts disagree with {column}"
    assert adapter.file_stat(path) == before
    axis_record=gene_axis_record(source,options)
    axis_path=Path(axis_record['path'])
    assert adapter.sha(axis_path)==axis_record['sha256'],'Bound gene axis drift'
    axis = pd.read_csv(axis_path, sep="\t", dtype=str, keep_default_na=False)
    assert axis.source_gene_index.tolist() == [str(i) for i in range(len(var))]
    assert axis.source_gene_id.tolist() == var.index.tolist() and var.index.is_unique, "Gene axis positional mismatch"
    axis_options=options.get('gene_axis',{})
    stable_column=axis_options.get('stable_id_column','official_feature_id')
    stable_ids=axis[stable_column]
    if axis_options.get('symbol_policy')=='stable_id_correspondence_preserve_source_symbols':
        assert np.array_equal(axis.source_gene_id.str.startswith('MT-'),axis.official_symbol.str.startswith('MT-')),'MT symbol semantics mismatch'
        assert axis[axis_options['local_stable_id_column']].equals(stable_ids),'Local/official stable gene IDs differ'
    elif axis_options.get('symbol_policy')=='stable_id_index_with_bound_symbols':
        assert var.index.tolist()==stable_ids.tolist(),'Source index is not the bound stable gene ID'
        assert var[axis_options['symbol_column']].tolist()==axis.official_symbol.tolist(),'Bound source symbols differ'
        assert axis.official_symbol.ne('').all() and axis.official_symbol.notna().all(),'Missing source gene symbols'
    else:
        assert ad.utils.make_index_unique(pd.Index(axis.official_symbol)).tolist()==var.index.tolist(),'Symbol axis policy mismatch'
    assert stable_ids.ne('').all() and stable_ids.is_unique
    original_var_columns = var.columns.tolist()
    native_id_column=source[axis_options.get('native_id_field','local_ensembl_column')]
    if native_id_column is not None:
        assert var[native_id_column].tolist()==stable_ids.tolist(),'Original stable gene ID mismatch'
    if "ens" in var:
        assert var.ens.tolist()==stable_ids.tolist()
    else:
        var['ens']=stable_ids.to_numpy()  # Exact bound IDs; original presence recorded below.
    if axis_options.get('symbol_policy')=='stable_id_index_with_bound_symbols':
        assert 'audit_source_gene_id' not in var
        var['audit_source_gene_id']=var.index.to_numpy()
        var.index=ad.utils.make_index_unique(pd.Index(axis.official_symbol.to_numpy()))
    depth_record=None
    if depth_policy.get('mode')=='current_axis_sum_only':
        assert not options['total_count_columns'],'Current-axis derived sum is not independent validation'
        derived=depth_policy['derived_column'];assert derived not in obs
        obs[derived]=totals
        depth_record={'mode':'current_axis_sum_only','derived_current_axis_sum_column':derived,
            'derived_value_is_independent_validation':False,'independent_same_axis_total_status':'not_available',
            'local_n_genes':len(var),'original_total_columns_preserved':[x for x in depth_policy.get('original_total_columns',[]) if x in obs],
            'difference_cause':'not_established; no assertion of missing genes or upstream filtering',
            'absent_genes_filled_with_zero':False}
    elif depth_policy:
        evidence=bound_record(manifest,depth_policy['evidence_key'],adapter)
        depth=json.loads(Path(evidence['path']).read_text())
        assert depth_policy['mode']=='earlier_full_axis' and depth['local_n_genes']==len(var)
        assert depth_policy['source_column'] in obs and not options['total_count_columns']
        absent_record=bound_record(manifest,depth_policy['absent_genes_key'],adapter)
        absent_axis=pd.read_csv(absent_record['path'],sep='\t',dtype=str,keep_default_na=False)
        official_positions=axis[axis_options['official_index_column']].astype(int)
        absent_positions=absent_axis[axis_options['official_index_column']].astype(int)
        assert official_positions.is_unique and absent_positions.is_unique
        assert not set(official_positions)&set(absent_positions)
        assert set(official_positions)|set(absent_positions)==set(range(depth['official_n_genes']))
        assert len(absent_axis)==depth['absent_local_genes']==depth['official_n_genes']-len(var)
        derived=depth_policy['derived_column'];assert derived not in obs
        obs[derived]=totals
        original_depth=obs[depth_policy['source_column']].to_numpy(dtype=float)
        assert np.isfinite(original_depth).all() and (original_depth>=0).all()
        depth_record={'mode':'different_axes_not_row_total_equality','original_depth_column':depth_policy['source_column'],
            'derived_current_axis_sum_column':derived,'derived_value_is_independent_validation':False,
            'independent_same_axis_total_status':'not_available','local_n_genes':len(var),'official_n_genes':depth['official_n_genes'],
            'n_unrepresented_genes':len(absent_axis),'absent_genes_filled_with_zero':False,
            'current_axis_sha256':hashlib.sha256(json.dumps(list(zip(var.index.tolist(),stable_ids.tolist()))).encode()).hexdigest(),
            'source_evidence':evidence,'absent_axis_evidence':absent_record,
            'n_current_totals_exceed_original_depth':int((totals>original_depth).sum()),
            'n_current_totals_equal_original_depth':int((totals==original_depth).sum()),
            'difference_min':float((original_depth-totals).min()),'difference_max':float((original_depth-totals).max())}
    normalization = {"dataset_id": selected["study_id"], "donor_ID": selected["donor_id"],
                     "sample_ID": selected["sample_id"], "disease": selected["official_diagnosis"]}
    changes = {}
    for field, value in normalization.items():
        original_present = field in obs
        if original_present:
            original_name = "source_original__" + field
            assert original_name not in obs
            obs[original_name] = obs[field].copy()
        obs[field] = value
        changes[field] = {"source_present": original_present, "normalized_value": value,
                          "evidence": "bound selected_groups entry", "original_copy": "source_original__"+field if original_present else None}
    adapter.validate_group_metadata(config, group, obs)
    extra_fields={}
    for field,manifest_field in options.get('group_metadata',{}).items():
        assert field not in obs and manifest_field in selected
        obs[field]=selected[manifest_field]
        extra_fields[field]={'value':selected[manifest_field],'origin':'bound selection group','source_field':manifest_field}
    for key in ("audit_source_file", "audit_source_row", "audit_global_cell_id"):
        assert key not in obs
    obs["audit_source_file"] = str(path)
    obs["audit_source_row"] = rows
    obs["audit_global_cell_id"] = [adapter.metacell_namespace(config, group)+"::"+quote(v,safe="") for v in obs.index]
    assert obs.audit_global_cell_id.is_unique
    # Preserve categorical missing versus literal empty/NA through H5AD and a
    # separate metadata bitmap; never fabricate a source n_counts column.
    raw = ad.AnnData(X=counts, obs=obs, var=var)
    raw.uns["counts_semantics"] = "lossless int64 original selected raw counts; complete source gene axis"
    raw.uns["eligible_for_oca"] = False
    if depth_record:
        raw.uns['input_axis_semantics']=('complete downloaded source axis; no gene values added or duplicated; original stable IDs retained' if depth_policy.get('mode')=='current_axis_sum_only' else 'complete retained local source axis; omitted official genes are unrepresented, not zero')
        raw.uns['count_depth_provenance_json']=json.dumps(depth_record)
    if not known_qc:
        raw.uns['doublet_QC_status']='unknown_absent_source_fields'
    raw.write_h5ad(output / "full_gene_raw_input.h5ad", compression="gzip")
    raw.obs.to_csv(output / "cell_metadata.tsv", sep="\t", index_label="source_cell_id")
    raw.obs.isna().to_csv(output / "cell_metadata_missingness.tsv", sep="\t", index_label="source_cell_id")
    raw.var.to_csv(output / "gene_metadata.tsv", sep="\t", index_label="source_gene_symbol")
    reread = ad.read_h5ad(output / "full_gene_raw_input.h5ad", backed="r")
    assert reread.obs_names.equals(obs.index) and reread.var_names.equals(var.index)
    for field in obs:
        assert reread.obs[field].astype(object).equals(obs[field].astype(object)), f"H5AD metadata roundtrip drift: {field}"
    reread.file.close()
    provenance = {"normalization": changes, "source_obs_columns": original_fields, "source_var_columns": original_var_columns,
        "n_counts_source_present": "n_counts" in original_fields, "checked_row_total_columns": options["total_count_columns"],
        "stable_gene_ID_source": {"path":str(axis_path),"sha256":axis_record['sha256'],
                                  "original_column":native_id_column,"normalized_column":"ens"},
        "qc_policy":options['qc_policy'],"group_metadata":extra_fields,
        "qc_vector_sha256":hashlib.sha256(json.dumps(list(zip(rows.tolist(),obs.index.tolist(),expected_flags.tolist()))).encode()).hexdigest() if known_qc else None,
        "doublet_status":"known_source_vector" if known_qc else "unknown_absent",
        "count_depth_semantics":depth_record}
    adapter.save_json(output / "normalization_provenance.json", provenance)
    record = {"status": "input_prepared", "donor": group, "n_cells": raw.n_obs, "n_genes": raw.n_vars,
        "nnz": raw.X.nnz, "total_counts": int(counts.sum()), "source_binding": binding, "sources": [before],
        "all_selected_rows_integer_nonnegative_finite":True,"all_row_totals_match_metadata":True if options['total_count_columns'] else None,
        "complete_selected_groups_verified":True,"qc_vector_bound_to_source_metadata":True if known_qc else None,
        "retained_predicted_doublet_true":int(expected_flags.sum()) if known_qc else None,
        "unknown_doublet_status_cells":0 if known_qc else raw.n_obs,"primary_identity":selected,
        "runtime": state, "input_adapter_sha256": adapter.sha(__file__),
        "raw_input_sha256": adapter.sha(output / "full_gene_raw_input.h5ad"),
        "normalization_provenance_sha256": adapter.sha(output / "normalization_provenance.json"),
        "eligible_for_oca": False}
    if 'construction_authorized' in manifest:
        record['construction_authorized']=manifest['construction_authorized']
    for view in options.get('annotation_views',[]):
        column=view['source_column'];assert column in raw.obs and view['name'].isalnum()
        frozen=verified_table(manifest,'selected_cell_metadata.tsv.gz',adapter,usecols=['group_id','source_row_index','cell_ID',column])
        frozen=frozen.loc[frozen.group_id==group]
        labels=raw.obs[column].astype(object).where(raw.obs[column].notna(),'\\N').astype(str)
        assert frozen.cell_ID.tolist()==raw.obs_names.tolist() and frozen[column].tolist()==labels.tolist(),'Bound author-label vector changed'
        target=labels.map(view['target_mapping']).fillna('other')
        for value,expected_field in view.get('expected_target_counts',{}).items():
            assert int(target.eq(value).sum())==selected[expected_field]
        pd.DataFrame({'source_cell_id':raw.obs_names,view['name']+'_label':labels.to_numpy(),
            view['name']+'_target_type':target.to_numpy(),'reference_cell_type':raw.obs.cell_type.astype(object).to_numpy()}).to_csv(
                output/(view['name']+'_labels.tsv'),sep='\t',index=False,na_rep='\\N')
        adapter.save_json(output/(view['name']+'_labels_provenance.json'),{
            'source_column':column,'evidence':bound_record(manifest,view['evidence_key'],adapter) if 'evidence_key' in view else None,
            'retained_reference_purity_column':config['reference_labels']['source_column'],
            'replaces_reference_purity_labels':False,'filters_input_cells':False,
            'target_counts':{str(k):int(v) for k,v in target.value_counts().items()}})
    if depth_record: adapter.save_json(output/'count_depth_validation.json',depth_record)
    adapter.save_json(output/'qc_evidence_status.json',{'status':'known_source_flags' if known_qc else 'unknown_absent_source_flags',
        'unknown_cells':record['unknown_doublet_status_cells'],'cells_filtered':0,
        'metacell_purity_status':'not_computed_preparation_only','formal_purity_gate_evaluable':known_qc,
        'formal_purity_gate_passed':None,'eligible_for_oca':False})
    adapter.save_json(output / "input_manifest.json", record)
    print(json.dumps({k:record[k] for k in ("status","donor","n_cells","n_genes","total_counts","retained_predicted_doublet_true")}),flush=True)
