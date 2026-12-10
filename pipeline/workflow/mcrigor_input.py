"""Single MC2 candidate IO bridge from the existing normalized MC2 outputs.

No study mapping or algorithm lives here. The existing preparer owns source
normalization; the unchanged official caller owns DETECT and all thresholds.
"""
from __future__ import annotations
import argparse
import collections
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import traceback

import anndata as ad
import numpy as np
import pandas as pd
from scipy import io, sparse

ROOT = Path(__file__).resolve().parent
EX = ROOT.parent
PILOT = EX / "pilot_mcrigor"
module_spec = importlib.util.spec_from_file_location("existing_mc2_adapter", EX / "pilot_mc2/run_mc2_pilot.py")
adapter = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(adapter)
sha, save = adapter.sha, adapter.save_json
FROZEN_CONFIG_SHA = "fd468d34f6b8a63b2f47cb814a445c7db71558de60458e7ef0f42e55fedc231f"
FROZEN_CALLER_SHA = "7355c38ab77174750478ad1fe82b45528537b3d75f2ebdc1c67fd835cd4bfda2"


def strings(values, name):
    values = list(values)
    assert all(isinstance(v, str) and v and not any(c in v for c in "\n\r\t") for v in values), f"Invalid {name}"
    assert len(set(values)) == len(values), f"Duplicate {name}"
    return values


def safe_component(value):
    assert isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value), "Unsafe output component"
    return value


def normalized_memberships(values):
    # Do not truncate floats or accept missing native indices as assigned MCs.
    numeric = pd.to_numeric(values, errors="raise").to_numpy()
    assert np.isfinite(numeric).all() and (numeric == np.floor(numeric)).all() and (numeric >= -1).all()
    return numeric.astype(np.int64)


def prepare(spec_path, output_root):
    assert os.environ.get("SLURM_JOB_ID") and os.environ.get("SLURM_NTASKS") == "1"
    assert 1 <= int(os.environ["SLURM_CPUS_PER_TASK"]) <= 4
    spec_path = Path(spec_path).resolve()
    spec = json.loads(spec_path.read_text())
    if spec.get('input_format')=='bound_candidate_references_v1':
        return prepare_references(spec_path,output_root)
    for key in ("study_id", "group_id", "donor_id", "sample_id"):
        assert isinstance(spec[key], str) and spec[key].strip() and spec[key].casefold() not in {"unknown", "none", "null", "na"}
    out = Path(output_root).resolve() / safe_component(spec["study_id"]) / safe_component(spec["group_id"])
    assert ROOT in out.parents, "Output must stay inside the workflow directory"
    prepared = Path(spec["prepared_input_dir"]).resolve()
    run = Path(spec["mc2_run_dir"]).resolve()
    project = Path(spec["project_export_dir"]).resolve()
    assert run in project.parents, "Project exports must belong to the selected run"
    for source in (prepared, run):
        assert out != source and out not in source.parents and source not in out.parents, "Input/output overlap"
    out.mkdir(parents=True, exist_ok=False)
    try:
        _prepare(spec_path, spec, prepared, run, project, out)
    except BaseException as error:
        save(out / "failure_prepare.json", {"status": "failed", "phase": "prepare", "exception": repr(error),
            "traceback": traceback.format_exc(), "group_id": spec["group_id"], "eligible_for_oca": False})
        raise
    return out


def _prepare(spec_path, spec, prepared, run, project, out):
    assert sha(PILOT / "config.json") == FROZEN_CONFIG_SHA, "Frozen evaluation config changed"
    assert sha(PILOT / "official_detect_call.R") == FROZEN_CALLER_SHA, "Common caller changed"
    cfg = json.loads((prepared / "config_snapshot.json").read_text())
    assert cfg["study"] == spec["study_id"]
    group = spec["group_id"]
    group_cfg = cfg["donors"][group]
    assert group_cfg.get("donor_ID", group) == spec["donor_id"] and group_cfg["sample_ID"] == spec["sample_id"]
    adapter.validate_prepared_config(cfg, prepared)
    inp = json.loads((prepared / "input_manifest.json").read_text())
    assert inp["status"] == "input_prepared" and inp["all_selected_rows_integer_nonnegative_finite"] is True
    binding = adapter.validate_source_binding(inp["source_binding"])
    selection = json.loads(Path(binding["selection_manifest_path"]).read_text())
    matches = [g for g in selection["selected_groups"] if g["group_id"] == group and g["study_id"] == spec["study_id"]]
    assert len(matches) == 1 and all(matches[0][k] == spec[k] for k in ("donor_id", "sample_id")), "Group not approved in bound selection"
    raw_path = prepared / "full_gene_raw_input.h5ad"
    checkpoint = json.loads((run / "checkpoint_manifest.json").read_text())
    assert checkpoint["phase"] == "official_completed" and checkpoint["donor"] == group
    assert Path(checkpoint["raw_input_path"]).resolve() == raw_path
    construction_config = None
    if "construction_config" in spec:
        construction_path = Path(spec["construction_config"]).resolve()
        assert sha(construction_path) == spec["construction_config_sha256"] == checkpoint["config_sha256"]
        construction_config = json.loads(construction_path.read_text())
        # A derived scientific configuration may reuse an exactly bound raw
        # input. Identity, source, boundaries and preprocessing must not drift.
        for key in ("study", "donors", "boundaries", "counts_input", "source_adapter", "preprocessing", "reference_labels"):
            assert construction_config[key] == cfg[key], f"Prepared/construction input contract drift: {key}"
    else:
        assert checkpoint["config_sha256"] == inp["runtime"]["config_sha256"]
    assert sha(raw_path) == inp["raw_input_sha256"] == checkpoint["raw_input_sha256"], "Raw input hash drift"
    for name, key in [("official_cell_assignments.h5ad", "official_cell_assignments_sha256"),
                      ("official_native_metacells.h5ad", "official_native_sha256")]:
        assert sha(run / name) == checkpoint[key], "Native checkpoint hash drift"
    source_files = [spec_path, prepared / "config_snapshot.json", prepared / "input_manifest.json", raw_path,
                    run / "checkpoint_manifest.json", run / "official_cell_assignments.h5ad",
                    run / "official_native_metacells.h5ad", project / "membership_and_cell_metadata.tsv",
                    project / "full_gene_raw_sums.h5ad", Path(binding["ready_path"]), Path(binding["selection_manifest_path"])]
    if construction_config is not None:
        source_files.append(construction_path)
    before = {str(p): sha(p) for p in source_files}
    raw = ad.read_h5ad(raw_path)
    counts = adapter.check_counts(raw.X)
    adapter.validate_group_metadata(cfg, group, raw.obs)
    cells, genes = strings(raw.obs_names, "cell IDs"), strings(raw.var_names, "gene IDs")
    assert raw.n_obs == matches[0]["expected_n_cells"] == group_cfg["expected_cells"]
    assert int(counts.sum()) == inp["total_counts"]
    native = ad.read_h5ad(run / "official_cell_assignments.h5ad")
    assert native.obs_names.equals(raw.obs_names), "Native cell order mismatch"
    assert native.var_names.is_unique and (raw.var_names.get_indexer(native.var_names) >= 0).all(), "Native gene axis mismatch"
    members = pd.read_csv(project / "membership_and_cell_metadata.tsv", sep="\t", index_col=0, dtype=str, keep_default_na=False)
    assert members.index.tolist() == cells
    assert members["audit_global_cell_id"].tolist() == raw.obs["audit_global_cell_id"].tolist()
    indices = normalized_memberships(native.obs["metacell"])
    assert np.array_equal(indices, normalized_memberships(members["native_metacell_index"]))
    assigned = indices >= 0
    full = ad.read_h5ad(project / "full_gene_raw_sums.h5ad")
    assert full.var_names.equals(raw.var_names), "Export/raw gene axis mismatch"
    assert full.obs_names.is_unique and full.n_obs > 0, "No assigned candidate metacells"
    ids = normalized_memberships(full.obs["native_metacell_index"])
    assert np.array_equal(ids, np.arange(full.n_obs)) and np.array_equal(np.unique(indices[assigned]), ids)
    grouping = sparse.csr_matrix((np.ones(assigned.sum(), dtype=np.int64),
        (indices[assigned], np.flatnonzero(assigned))), shape=(full.n_obs, raw.n_obs))
    # Sparse multiplication may serialize valid rows with unsorted column
    # indices. Sort the local copy only; duplicate coordinates still fail the
    # canonical-format guard and the saved raw sums remain unchanged.
    saved_sums = full.X.copy()
    saved_sums.sort_indices()
    sums = adapter.check_counts(saved_sums)
    assert (grouping @ counts - sums).nnz == 0, "Saved raw sums disagree with official membership"
    crosswalk = []
    for i, global_id in enumerate(full.obs_names):
        mask = indices == i
        assert members.loc[mask, "global_metacell_id"].eq(global_id).all()
        assert int(mask.sum()) == full.obs.iloc[i]["n_cells"]
        crosswalk.append({"candidate_id": "1", "method": "MC2", "safe_metacell_id": f"C1M{i:06d}",
            "native_metacell_index": i, "global_metacell_id": global_id, "n_cells": int(mask.sum()),
            "expected_ZeroRate_full_gene_axis": 1 - float((sums.getrow(i) > 0).sum()) / raw.n_vars})
    assert members.loc[~assigned, "global_metacell_id"].eq("").all(), "Unassigned cell has MC ID"
    label_column = cfg["reference_labels"]["source_column"]
    assert label_column == "cell_type", "Normalize label field explicitly before evaluation"
    labels = raw.obs[[label_column, "audit_global_cell_id", "donor_ID", "sample_ID"]].copy()
    labels["cell_type_is_missing"] = labels.cell_type.isna()
    labels.to_csv(out / "source_labels.tsv", sep="\t", index_label="source_cell_id")
    membership = pd.DataFrame({"1": [f"C1M{i:06d}" if i >= 0 else "" for i in indices]}, index=raw.obs_names)
    membership.to_csv(out / "candidate_membership.tsv", sep="\t", index_label="source_cell_id")
    pd.DataFrame(crosswalk).to_csv(out / "metacell_crosswalk.tsv", sep="\t", index=False)
    io.mmwrite(out / "raw_counts_genes_by_cells.mtx", counts.T, field="integer", symmetry="general")
    (out / "cells.txt").write_text("\n".join(cells) + "\n")
    (out / "genes.txt").write_text("\n".join(genes) + "\n")
    original = json.loads((PILOT / "config.json").read_text())
    evaluation = {k: original[k] for k in ("package", "package_version", "source_commit", "seed", "detect_kwargs")}
    evaluation.update(candidate_ids=["1"], target="1", fields=["cell_type"], purity_metric="cell_type_purity",
                      summary_weight=original["summary"]["weight"], eligible_for_oca=False)
    save(out / "config_snapshot.json", evaluation)
    shutil.copyfile(PILOT / "config.json", out / "frozen_config_source.json")
    source_files_sha = {str(p): sha(p) for p in source_files}
    assert before == source_files_sha, "Input changed while preparing evaluation"
    payloads = ["source_labels.tsv", "candidate_membership.tsv", "metacell_crosswalk.tsv",
                "raw_counts_genes_by_cells.mtx", "cells.txt", "genes.txt", "config_snapshot.json", "frozen_config_source.json"]
    manifest = {"status": "single_candidate_input_prepared", **{k: spec[k] for k in ("study_id", "group_id", "donor_id", "sample_id")},
        "synthetic_fixture": spec.get("synthetic_fixture", False), "source_binding": binding,
        "n_cells": raw.n_obs, "n_genes": raw.n_vars, "n_assigned": int(assigned.sum()), "n_unassigned": int((~assigned).sum()),
        "n_metacells": full.n_obs, "total_counts": int(counts.sum()), "raw_input_sha256": sha(raw_path),
        "config_sha256": sha(out / "config_snapshot.json"), "frozen_config_sha256": FROZEN_CONFIG_SHA,
        "helper_sha256": FROZEN_CALLER_SHA, "caller_sha256": sha(ROOT / "mcrigor_call.R"),
        "preparation_script_sha256": sha(__file__), "core_adapter_sha256": sha(EX / "pilot_mc2/run_mc2_pilot.py"),
        "files_sha256": {name: sha(out / name) for name in payloads}, "source_files_sha256": source_files_sha,
        "counts_path": str(out / "raw_counts_genes_by_cells.mtx"), "cells_path": str(out / "cells.txt"), "genes_path": str(out / "genes.txt"),
        "candidate_ids_are_graining_values": False, "gene_axis": "complete original per-group axis; no cross-study join",
        "detect_called": False, "eligible_for_oca": False}
    save(out / "input_manifest.json", manifest)


def prepare_references(spec_path, output_root):
    """Adapt hash-bound common expression and candidate tables; no DETECT."""
    assert os.environ.get('SLURM_NTASKS')=='1' and 1<=int(os.environ['SLURM_CPUS_PER_TASK'])<=4
    spec_path=Path(spec_path).resolve();spec=json.loads(spec_path.read_text())
    assert spec['input_format']=='bound_candidate_references_v1'
    authorized=Path(spec['allowed_output_root']).resolve();output_root=Path(output_root).resolve()
    assert output_root==authorized,'Unapproved output root'
    assert any(base==output_root or base in output_root.parents for base in (ROOT,ROOT.parent/'comparison')),'Output outside authorized workspace'
    bindings={str(spec_path):sha(spec_path)}
    def bind(record):
        path=Path(record['path']).resolve()
        assert sha(path)==record['sha256'],f'Reference hash drift: {path}'
        if 'stat' in record:
            current=adapter.file_stat(path)
            assert all(current[k]==record['stat'][k] for k in ('realpath','size_bytes','mtime_ns','inode')),'Reference version drift'
        bindings[str(path)]=record['sha256'];return path
    references_path=bind(spec['input_references']);references=json.loads(references_path.read_text())
    config_path=bind(spec['evaluation_config']);cfg=json.loads(config_path.read_text())
    if 'comparison_manifest' in spec: bind(spec['comparison_manifest'])
    assert sha(PILOT/'config.json')==FROZEN_CONFIG_SHA and sha(PILOT/'official_detect_call.R')==FROZEN_CALLER_SHA
    frozen=json.loads((PILOT/'config.json').read_text())
    for key in ('package','package_version','source_commit','seed','detect_kwargs'):assert cfg[key]==frozen[key],'Scientific config drift'
    ids=cfg['candidate_ids']
    assert ids and len(ids)==len(set(ids)) and all(isinstance(cid,str) and re.fullmatch('[1-9][0-9]*',cid) for cid in ids)
    assert cfg.get('candidate_order',ids)==ids and cfg['target'] in ids
    assert cfg['fields']==['cell_type'] and cfg['purity_metric']=='cell_type_purity' and cfg['summary_weight']==.5
    assert set(cfg['candidate_methods'])==set(ids)
    for key in ('study_id','group_id','donor_id','sample_id'):
        assert isinstance(references[key],str) and references[key] and references[key].casefold() not in {'unknown','na','none','null'}
    out=output_root/safe_component(references['study_id'])/safe_component(references['group_id'])
    files={k:bind(references[k]) for k in ('raw_input','current_input_manifest','common_counts_mtx','cells','genes','labels',
        'previous_single_candidate_input_manifest','new_membership','new_crosswalk')}
    for protected in (files['raw_input'].parent,files['common_counts_mtx'].parent):
        assert out!=protected and out not in protected.parents and protected not in out.parents,'Output overlaps existing input'
    out.mkdir(parents=True,exist_ok=False)
    try:
        inp=json.loads(files['current_input_manifest'].read_text());previous=json.loads(files['previous_single_candidate_input_manifest'].read_text())
        binding=adapter.validate_source_binding(inp['source_binding'])
        assert references['raw_input']['sha256']==inp['raw_input_sha256']==previous['raw_input_sha256']
        for key,name in [('common_counts_mtx','raw_counts_genes_by_cells.mtx'),('cells','cells.txt'),('genes','genes.txt'),('labels','source_labels.tsv')]:
            assert references[key]['sha256']==previous['files_sha256'][name],'Common expression/axis binding differs'
        raw=ad.read_h5ad(files['raw_input'],backed='r')
        try:
            source_cfg_path=files['raw_input'].parent/'config_snapshot.json'
            source_cfg=json.loads(source_cfg_path.read_text());bindings[str(source_cfg_path)]=sha(source_cfg_path)
            adapter.validate_prepared_config(source_cfg,files['raw_input'].parent)
            adapter.validate_execution_authorization(source_cfg,'evaluate')
            adapter.validate_group_metadata(source_cfg,references['group_id'],raw.obs)
            assert source_cfg['study']==references['study_id']
            assert raw.obs.donor_ID.eq(references['donor_id']).all() and raw.obs.sample_ID.eq(references['sample_id']).all(),'Cross-group members'
            cells=strings(files['cells'].read_text().splitlines(),'cell IDs');genes=strings(files['genes'].read_text().splitlines(),'gene IDs')
            assert cells==raw.obs_names.tolist() and genes==raw.var_names.tolist(),'Expression axes/order differ'
            assert raw.shape==(references['n_cells'],references['n_genes'])
            labels=pd.read_csv(files['labels'],sep='\t',dtype=str,keep_default_na=False)
            assert labels.source_cell_id.tolist()==cells and labels.donor_ID.eq(references['donor_id']).all() and labels.sample_ID.eq(references['sample_id']).all()
            assert labels.cell_type_is_missing.isin(['True','False']).all()
            assert labels.cell_type_is_missing.eq('True').tolist()==raw.obs.cell_type.isna().tolist()
            label_values=raw.obs.cell_type.astype(object).fillna('').astype(str).to_numpy()
            assert labels.cell_type.tolist()==label_values.tolist(),'Reference labels changed'
            members=pd.read_csv(files['new_membership'],sep='\t',dtype=str,keep_default_na=False)
            assert members.columns.tolist()==['source_cell_id',*ids] and members.source_cell_id.tolist()==cells,'Candidate cell order/columns differ'
            assert members.source_cell_id.is_unique,'Duplicate cell membership'
            cross=pd.read_csv(files['new_crosswalk'],sep='\t',dtype=str,keep_default_na=False)
            assert cross.group_id.eq(references['group_id']).all(),'Cross-group metacell rows'
            assert set(cross.candidate_id)==set(ids) and cross.safe_metacell_id.is_unique,'Candidate alias collision'
            assert cross.safe_metacell_id.str.fullmatch('[A-Za-z][A-Za-z0-9]*').all(),'Unsafe candidate alias'
            if 'MC2' in references:
                old_alias=bind(references['MC2']['prepared_alias_membership'])
                original=pd.read_csv(old_alias,sep='\t',dtype=str,keep_default_na=False)
                assert original.source_cell_id.tolist()==cells and original['1'].tolist()==members['1'].tolist(),'MC2 membership changed'
            counts=io.mmread(files['common_counts_mtx'])
            assert counts.shape==(len(genes),len(cells))
            assert np.isfinite(counts.data).all() and (counts.data>=0).all() and (counts.data==np.floor(counts.data)).all()
            count_rows=counts.T.tocsr();assert count_rows.nnz==counts.nnz,'Duplicate count coordinates'
            count_rows=adapter.check_counts(count_rows)
            assert int(count_rows.sum())==inp['total_counts']==previous['total_counts']
            rules=source_cfg['reference_labels'];invalid=set(rules['invalid_labels_casefold'])
            valid=np.array([v.casefold() not in invalid and not any(s in v.casefold() for s in rules['invalid_label_contains_casefold']) for v in label_values])
            known_qc='predicted_doublet' in raw.obs
            if known_qc:
                assert raw.obs.predicted_doublet.map(lambda x:isinstance(x,(bool,np.bool_))).all(),'Reference purity QC is not evaluable'
                valid &= ~raw.obs.predicted_doublet.to_numpy(dtype=bool)
            else:
                assert source_cfg.get('source_adapter',{}).get('qc_policy')=='preserve_bound_absence','Missing bound QC absence policy'
                assert raw.uns.get('doublet_QC_status')=='unknown_absent_source_fields','Missing prepared QC absence evidence'
            assigned_counts={};unassigned_counts={};mc_counts={};seen=set();extra={}
            for cid in ids:
                sub=cross.loc[cross.candidate_id==cid]
                assert sub.method.eq(cfg['candidate_methods'][cid]).all()
                aliases=set(members[cid])- {''}
                assert not seen&aliases,'Cross-candidate alias overlap'
                seen |= aliases
                assert aliases==set(sub.safe_metacell_id),'Candidate alias membership mismatch'
                assigned_counts[cid]=int(members[cid].ne('').sum());unassigned_counts[cid]=len(cells)-assigned_counts[cid];mc_counts[cid]=len(sub)
                assert assigned_counts[cid]==references['n_assigned_by_candidate'][cid]
                assert unassigned_counts[cid]==references['n_unassigned_by_candidate'][cid]
                for index,row in sub.iterrows():
                    mask=members[cid].eq(row.safe_metacell_id).to_numpy();n=int(mask.sum())
                    assert n==int(row.n_cells) and n>0,'Candidate metacell size mismatch'
                    identity=row.get('global_metacell_id','') or row.get('legacy_mc_key','')
                    assert identity,'Missing candidate identity'
                    if not row.get('global_metacell_id',''):
                        decoded=json.loads(identity)
                        assert isinstance(decoded,list) and len(decoded)==2 and all(isinstance(x,str) and x for x in decoded),'Invalid legacy file/ID key'
                    sums=count_rows[mask].sum(axis=0)
                    counts_by_label=collections.Counter(label_values[mask&valid])
                    dominant,dominant_n=sorted(counts_by_label.items(),key=lambda p:(-p[1],p[0]))[0] if counts_by_label else ('',0)
                    extra[index]={'candidate_metacell_id':identity,'expected_ZeroRate_full_gene_axis':1-float(np.count_nonzero(sums))/len(genes),
                        'full_gene_total_counts':int(sums.sum()),'dominant_valid_reference_type':dominant,
                        'reference_purity_all_members':dominant_n/n,'reference_purity_ge_0_80':dominant_n/n>=rules['purity_threshold_inclusive']}
                    if not known_qc:
                        extra[index].update(label_only_dominant_reference_type=dominant,label_only_dominant_reference_n=dominant_n,
                            label_only_purity_all_members=dominant_n/n,dominant_valid_reference_type='',
                            reference_purity_all_members=None,reference_purity_ge_0_80=None,
                            reference_qc_status='not_evaluable_missing_doublet_evidence')
            for key in next(iter(extra.values())):
                cross[key]=[extra[i][key] for i in cross.index]
            assert not cross.duplicated(['candidate_id','candidate_metacell_id']).any(),'Duplicate source MC identity'
        finally:raw.file.close()
        members.to_csv(out/'candidate_membership.tsv',sep='\t',index=False)
        cross.to_csv(out/'metacell_crosswalk.tsv',sep='\t',index=False)
        save(out/'config_snapshot.json',cfg);shutil.copyfile(PILOT/'config.json',out/'frozen_config_source.json')
        if references.get('expected_feature_ids') is not None:expected_features=bind(references['expected_feature_ids'])
        else:expected_features=None
        if 'new_full_ledger' in references:bind(references['new_full_ledger'])
        assert all(sha(p)==digest for p,digest in bindings.items()),'References changed during preparation'
        manifest={'status':'candidate_reference_input_prepared',**{k:references[k] for k in ('study_id','group_id','donor_id','sample_id','n_cells','n_genes')},
            'candidate_ids':ids,'n_assigned_by_candidate':assigned_counts,'n_unassigned_by_candidate':unassigned_counts,'n_metacells_by_candidate':mc_counts,
            'total_counts':inp['total_counts'],'raw_input_sha256':inp['raw_input_sha256'],'source_binding':binding,
            'counts_path':str(files['common_counts_mtx']),'cells_path':str(files['cells']),'genes_path':str(files['genes']),'labels_path':str(files['labels']),
            'expected_feature_ids_path':str(expected_features) if expected_features else None,'authorized_output_root':str(authorized),
            'config_sha256':sha(out/'config_snapshot.json'),'frozen_config_sha256':FROZEN_CONFIG_SHA,'helper_sha256':FROZEN_CALLER_SHA,
            'caller_sha256':sha(ROOT/'mcrigor_call.R'),'preparation_script_sha256':sha(__file__),
            'source_files_sha256':bindings,'files_sha256':{n:sha(out/n) for n in ['config_snapshot.json','frozen_config_source.json','candidate_membership.tsv','metacell_crosswalk.tsv']},
            'synthetic_fixture':references.get('synthetic_fixture',False),'expression_copied':False,'candidate_ids_are_graining_values':False,
            'reference_label_rules':rules,'detect_called':False,'eligible_for_oca':False}
        if not known_qc:manifest['doublet_QC_status']='unknown_absent; expression evaluation remains permitted; no purity gating'
        save(out/'input_manifest.json',manifest)
    except BaseException as error:
        save(out/'failure_prepare.json',{'phase':'prepare_references','status':'failed','exception':repr(error),'traceback':traceback.format_exc(),'eligible_for_oca':False})
        raise
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group_json", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.group_json, args.output_root))
