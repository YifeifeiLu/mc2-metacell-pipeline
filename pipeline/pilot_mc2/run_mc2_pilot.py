"""Input/output adapter around unmodified official MC2 0.9.5 public functions.

Run `prepare DONOR` before root review/construction, then `construct DONOR ATTEMPT`.
Every invocation must be inside a freshly checked existing Slurm allocation.
"""
from __future__ import annotations

import argparse
import collections
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import logging
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import time
import traceback
from urllib.parse import quote

import anndata as ad
import h5py
import metacells as mc
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
INPUT_ROOT = ROOT / "inputs"
OUTPUT_ROOT = ROOT / "runs"
PREPARATION = ROOT.parents[1]
AUDIT = ROOT.parent / "input_audit"
REPOSITORY = Path(os.environ.get("METACELLS_REPO", PREPARATION / "repositories/metacells"))
sys.path.insert(0, str(ROOT.parent))
from metadata_export import export_metadata, diagnosis_metadata


def resolve_data_roots(config, input_root, output_root):
    """Keep the code root stable; new studies must explicitly isolate their data."""
    legacy = (ROOT / "inputs", ROOT / "runs")
    if config["study"] != "GSE157827":
        assert input_root is not None and output_root is not None, "New study requires explicit input/output roots"
    paths = tuple(Path(p).resolve() if p is not None else default for p, default in zip((input_root, output_root), legacy))
    assert paths[0] != paths[1], "Input and output roots must differ"
    if config["study"] != "GSE157827":
        assert all(p != old and old not in p.parents and p not in old.parents for p in paths for old in legacy), "New study overlaps historical roots"
    return paths


def metacell_namespace(config, group):
    spec = config["donors"][group]
    donor = spec.get("donor_ID", group)
    parts = [config["study"], spec["sample_ID"]] if config["study"] == "GSE157827" else [config["study"], donor, spec["sample_ID"], group]
    assert all(isinstance(p, str) and p.strip() and p.strip().casefold() not in {"unknown", "na", "nan", "none", "null"} for p in parts), "Missing namespace identity"
    # Historical IDs remain byte-for-byte identical; new source IDs are escaped, never coerced.
    return "::".join(parts if config["study"] == "GSE157827" else [quote(p, safe="") for p in parts])


def validate_source_binding(binding):
    """Bind handoff bytes only; this is NOT full selected counts/source validation.

    The source-specific preparer must also validate file versions, the complete
    selected group membership, original fields, axes and every selected count.
    """
    ready_path = Path(binding["ready_path"])
    assert sha(ready_path) == binding["ready_sha256"], "Source READY hash changed"
    ready = json.loads(ready_path.read_text())
    assert ready["status"] == "ready_for_preparation" and ready["blocking_issues"] == [], "Source handoff is blocked"
    manifest = Path(ready["selection_manifest_path"])
    if not manifest.is_absolute():
        manifest = ready_path.parent / manifest
    assert manifest.resolve() == Path(binding["selection_manifest_path"]).resolve(), "Source manifest path changed"
    assert sha(manifest) == ready["selection_manifest_sha256"] == binding["selection_manifest_sha256"], "Source manifest hash changed"
    return dict(binding)


def validate_group_metadata(config, group, obs):
    spec = config["donors"][group]
    expected = {**config["boundaries"], "donor_ID": spec.get("donor_ID", group),
                "sample_ID": spec["sample_ID"], "disease": spec["disease"]}
    for key, value in expected.items():
        assert key in obs and obs[key].eq(value).fillna(False).all(), f"Boundary mismatch {key}"


def validate_execution_authorization(config, phase):
    """A preparation-only handoff must not implicitly become a scientific run."""
    if phase == "prepare":
        return
    authorization = config.get("execution_authorization", {})
    key = "evaluation_authorized" if phase == "evaluate" else "construction_authorized"
    assert authorization.get(key, True) is not False, f"{phase} not authorized; preparation only"
    if "source_adapter" in config:
        binding = validate_source_binding(config["source_adapter"]["source_binding"])
        ready = json.loads(Path(binding["ready_path"]).read_text())
        assert ready.get("construction_authorized", True) is not False, "Source handoff authorizes preparation only"


def validate_export_axes(raw, clean, native):
    assert raw.obs_names.is_unique and raw.var_names.is_unique
    assert clean.obs_names.equals(raw.obs_names), "Checkpoint membership cell order differs from raw input"
    assert clean.var_names.is_unique and native.var_names.equals(clean.var_names), "Native/construction gene axes differ"
    positions = raw.var_names.get_indexer(clean.var_names)
    assert np.all(positions >= 0), "Construction gene missing from original axis"
    # AnnData may prune unused categorical levels when slicing; compare IDs, not their storage categories.
    assert raw.var.iloc[positions]["ens"].astype(object).equals(clean.var["ens"].astype(object)), "Construction gene identity differs"


def export_saved_metadata(input_dir, project, output, study_id):
    """Metadata-only entry point; reuse saved membership without reconstruction."""
    return export_metadata(Path(input_dir)/"cell_metadata.tsv", output,
                           study_id=study_id, run=Path(project).parent,
                           method="MC2", project=project)


def json_value(x):
    if isinstance(x, (np.generic,)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)


def save_json(path, content):
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False, default=json_value)+"\n")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_stat(path):
    p = Path(path)
    s = p.stat()
    return {"path":str(p),"realpath":str(p.resolve()),"size_bytes":s.st_size,"mtime_ns":s.st_mtime_ns,"inode":s.st_ino,"device":s.st_dev}


def decode(x):
    if isinstance(x, bytes):
        return x.decode()
    if isinstance(x, np.generic):
        return x.item()
    return x


def read_column(node):
    if isinstance(node,h5py.Dataset):
        return [decode(x) for x in node[...]]
    if "categories" in node and "codes" in node:
        categories = read_column(node["categories"])
        return [categories[int(i)] if i>=0 else None for i in node["codes"][...]]
    if "values" in node and "mask" in node:
        return [None if m else x for x,m in zip(read_column(node["values"]),node["mask"][...])]
    raise ValueError(f"Unsupported metadata encoding {node.name}")


def dataframe(group):
    index_key = decode(group.attrs.get("_index","_index"))
    columns = {k:read_column(v) for k,v in group.items()}
    return pd.DataFrame(columns, index=pd.Index(columns.pop(index_key), name=None))


def read_count_rows(group, rows):
    """Read only selected CSR rows, coalescing contiguous row ranges for I/O."""
    assert decode(group.attrs["encoding-type"]) == "csr_matrix"
    shape = tuple(map(int,group.attrs["shape"]))
    assert rows.size and np.all(np.diff(rows)>0)
    boundaries = np.r_[0,np.flatnonzero(np.diff(rows)>1)+1,len(rows)]
    chunks = []
    for left,right in zip(boundaries[:-1],boundaries[1:]):
        first,last = int(rows[left]),int(rows[right-1])+1
        pointers = group["indptr"][first:last+1]
        start,stop = int(pointers[0]),int(pointers[-1])
        chunks.append(sparse.csr_matrix((group["data"][start:stop],group["indices"][start:stop],pointers-start),shape=(last-first,shape[1])))
    result = sparse.vstack(chunks,format="csr")
    # CSR storage may be unsorted without changing its values. Preserve entries;
    # duplicate coordinates remain rejected by the canonical-format check.
    if not result.has_sorted_indices:
        result.sort_indices()
    assert result.shape == (len(rows),shape[1]) and result.has_canonical_format
    return result


def check_counts(matrix):
    assert sparse.isspmatrix_csr(matrix) and matrix.shape[0]>0 and matrix.shape[1]>0
    assert matrix.has_canonical_format
    assert np.all(np.isfinite(matrix.data)), "Nonfinite count"
    assert np.all(matrix.data>=0), "Negative count"
    assert np.all(matrix.data==np.floor(matrix.data)), "Fractional count"
    assert not matrix.data.size or matrix.data.max()<2**53, "Count exceeds exact integer input range"
    integers = matrix.astype(np.int64)
    assert np.all(integers.data==matrix.data)
    return integers


def official_state(config):
    git = lambda *args: subprocess.check_output(["git","-C",str(REPOSITORY),*args],text=True).strip()
    state = {"head":git("rev-parse","HEAD"),"git_status_porcelain":git("status","--porcelain")}
    assert state["head"]==config["source_commit"] and not state["git_status_porcelain"]
    assert importlib.metadata.version("metacells")==config["package_version"]
    installed = Path(mc.__file__).resolve().parent
    matches = []
    for source in sorted((REPOSITORY/"metacells").rglob("*.py")):
        relative = source.relative_to(REPOSITORY/"metacells")
        if "__pycache__" in relative.parts or relative.name=="should_check_avx2.py":
            continue
        assert sha(source)==sha(installed/relative), f"Installed source mismatch: {relative}"
        matches.append(str(relative))
    state["installed_python_sources_verified"] = matches
    state["installed_package_path"] = str(installed)
    return state


def runtime(config):
    assert os.getenv("SLURM_JOB_ID"), "Slurm required"
    assert int(os.environ["SLURM_NTASKS"])==1
    processors = int(os.environ["SLURM_CPUS_PER_TASK"])
    assert 1<=processors<=config["parallelism"]["max_processors"]
    assert mc.ut.get_processors_count()==processors
    return {"timestamp_utc":datetime.now(timezone.utc).isoformat(),"hostname":platform.node(),
            "python":sys.version,"executable":sys.executable,"slurm_job_id":os.environ["SLURM_JOB_ID"],
            "slurm_step_id":os.getenv("SLURM_STEP_ID"),"ntasks":1,"cpus_per_task":processors,
            "versions":{p:importlib.metadata.version(p) for p in ["metacells","anndata","numpy","pandas","scipy","scanpy","numba","h5py"]},
            "config_path":str(CONFIG_PATH),"config_sha256":sha(CONFIG_PATH),"adapter_sha256":sha(__file__),
            "input_root":str(INPUT_ROOT),"output_root":str(OUTPUT_ROOT),
            "observation_log_level":os.getenv("MC2_LOG_LEVEL","INFO"),
            "metadata_export_sha256":sha(ROOT.parent/"metadata_export.py"),"official_source":official_state(config)}


def source_identity(config,donor):
    assert config["study"] == "GSE157827", "New study requires verified source handoff preparation; legacy study identity cannot be reused"
    path = PREPARATION/"sources/GSE157827_samples.soft.txt"
    expected_hash = json.loads((AUDIT/"audit_summary.json").read_text())["primary_identity_reconciliation"]["sample_metadata_sha256"]
    assert sha(path)==expected_hash
    selected = {}
    sid = None
    for line in path.read_text().splitlines():
        if line.startswith("^SAMPLE = "):
            sid = line.split(" = ",1)[1]
        elif sid==config["donors"][donor]["sample_ID"] and " = " in line:
            key,value = line.split(" = ",1)
            selected.setdefault(key,[]).append(value)
    assert selected["!Sample_title"]==[donor]
    assert "diagnosis: "+config["donors"][donor]["GEO_diagnosis"] in selected["!Sample_characteristics_ch1"]
    assert "tissue: prefrontal cortex" in selected["!Sample_characteristics_ch1"]
    return {"primary_metadata_path":str(path),"sha256":expected_hash,"sample":selected}


def prepare(config,donor,output):
    state = runtime(config)
    identity = source_identity(config,donor)
    audit = json.loads((AUDIT/"input_audit.json").read_text())
    blocks,metadata,source_records = [],[],[]
    first_var = None
    spec = config["donors"][donor]
    for entry in sorted(audit["files"],key=lambda x:x["source"]["path"]):
        path = Path(entry["source"]["path"])
        before = file_stat(path)
        assert before==entry["source"], f"Source changed since audit: {path}"
        with h5py.File(path,"r") as f:
            donors = np.asarray(read_column(f["obs/donor_ID"]),dtype=object)
            rows = np.flatnonzero(donors==donor)
            if not len(rows):
                continue
            obs = dataframe(f["obs"]).iloc[rows].copy()
            var = dataframe(f["var"])
            assert obs.index.is_unique and var.index.is_unique and var["ens"].is_unique
            if first_var is None:
                first_var=var
            else:
                assert first_var.index.equals(var.index) and first_var["ens"].equals(var["ens"])
            assert obs["donor_ID"].eq(donor).all()
            for key,value in {**config["boundaries"],"sample_ID":spec["sample_ID"],"disease":spec["disease"]}.items():
                assert obs[key].eq(value).all(), f"Boundary mismatch {key}"
            assert obs["cell_ID"].astype(str).equals(pd.Series(obs.index.astype(str),index=obs.index,name="cell_ID"))
            assert not obs["predicted_doublet"].astype(bool).any(), "Selected group's QC flags changed"
            counts=check_counts(read_count_rows(f[config["counts_input"]],rows))
            totals=np.asarray(counts.sum(axis=1)).ravel()
            assert np.array_equal(totals,obs["total_counts"].to_numpy()), "Full selected counts disagree with stored total_counts"
            assert np.array_equal(totals,obs["n_counts"].to_numpy()), "Full selected counts disagree with stored n_counts"
            for key in ("audit_source_file","audit_source_row","audit_global_cell_id"):
                assert key not in obs
            obs["audit_source_file"]=str(path)
            obs["audit_source_row"]=rows
            obs["audit_global_cell_id"]=[f"{metacell_namespace(config,donor)}::{x}" for x in obs.index]
            blocks.append(counts)
            metadata.append(obs)
            source_records.append({**before,"selected_rows":len(rows)})
        assert file_stat(path)==before
    assert blocks and first_var is not None
    matrix=sparse.vstack(blocks,format="csr")
    obs=pd.concat(metadata,axis=0)
    assert len(obs)==spec["expected_cells"] and obs.index.is_unique and obs["audit_global_cell_id"].is_unique
    raw=ad.AnnData(X=matrix,obs=obs,var=first_var.copy())
    raw.uns["counts_semantics"]="original selected local layers/counts, cast losslessly to int64; all input genes preserved"
    raw.uns["eligible_for_oca"]=False
    raw.write_h5ad(output/"full_gene_raw_input.h5ad",compression="gzip")
    raw.obs.to_csv(output/"cell_metadata.tsv",sep="\t",index_label="source_cell_id")
    raw.var.to_csv(output/"gene_metadata.tsv",sep="\t",index_label="source_gene_symbol")
    manifest={"status":"input_prepared","donor":donor,"n_cells":raw.n_obs,"n_genes":raw.n_vars,"nnz":raw.X.nnz,
              "total_counts":int(raw.X.sum()),"all_selected_rows_integer_nonnegative_finite":True,"all_row_totals_match_metadata":True,
              "sources":source_records,"primary_identity":identity,"runtime":state,"raw_input_sha256":sha(output/"full_gene_raw_input.h5ad")}
    save_json(output/"input_manifest.json",manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k not in ("sources","primary_identity","runtime")}),flush=True)


def dispatch_prepare(config, donor, output):
    """Keep the legacy default; approved new sources use one format adapter."""
    if "source_adapter" not in config:
        return prepare(config, donor, output)
    path = ROOT.parent / "workflow/input_adapter.py"
    module_spec = importlib.util.spec_from_file_location("selected_h5ad_input", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    shutil.copyfile(path, output / "input_adapter_snapshot.py")
    return module.prepare_selected_h5ad(config, donor, output, sys.modules[__name__])


def effective_arguments(function,overrides):
    result={name:p.default for name,p in inspect.signature(function).parameters.items()
            if name!="adata" and p.default is not inspect.Parameter.empty}
    result.update(overrides)
    inspect.signature(function).bind_partial(**result)
    return result


def validate_prepared_config(config,prepared):
    manifest=json.loads((prepared/"input_manifest.json").read_text())
    if config["study"] != "GSE157827":
        validate_source_binding(manifest["source_binding"])
    source=Path(manifest["runtime"].get("config_path",ROOT/"config.json"))
    assert sha(source)==manifest["runtime"]["config_sha256"], "Prepared configuration source changed"
    old=json.loads((prepared/"config_snapshot.json").read_text())
    assert old==json.loads(source.read_text()), "Prepared configuration snapshot differs"
    # Construction overrides/run IDs do not change prepared raw cells or genes.
    ignore={"construction_kwargs","baseline_id"}
    assert {k:v for k,v in config.items() if k not in ignore}=={k:v for k,v in old.items() if k not in ignore}, "Prepared input/configuration contract differs"
    return {"prepared_config_source":str(source),"prepared_config_sha256":sha(source),
            "selected_config_path":str(CONFIG_PATH),"selected_config_sha256":sha(CONFIG_PATH),
            "input_contract_unchanged":True}


def validate_run_authorization(config, donor, prepared, authorization_path, phase):
    """Bind a later explicit run instruction without rewriting prepared evidence."""
    record=json.loads(Path(authorization_path).read_text())
    assert record["schema"]=="prepared_construction_authorization_v1"
    assert phase in ("construct","export","evaluate") and phase in record["allowed_phases"], "Phase outside run authorization"
    assert donor in record["groups"] and donor in config["donors"], "Group outside run authorization"
    instruction=record["user_instruction"]
    assert sha(instruction["path"])==instruction["sha256"], "Run instruction changed"
    binding=validate_source_binding(config["source_adapter"]["source_binding"])
    assert record["source_binding"]==binding, "Authorized source binding differs"
    selected=record["groups"][donor]
    assert selected["study_id"]==config["study"] and Path(selected["prepared_input_dir"]).resolve()==prepared.resolve()
    assert config==json.loads(CONFIG_PATH.read_text()), "Selected scientific configuration differs"
    assert sha(CONFIG_PATH)==selected["config_sha256"], "Authorized configuration changed"
    validate_prepared_config(config,prepared)
    assert sha(prepared/"input_manifest.json")==selected["input_manifest_sha256"], "Authorized input manifest changed"
    manifest=json.loads((prepared/"input_manifest.json").read_text())
    assert manifest["source_binding"]==binding and manifest["raw_input_sha256"]==selected["raw_input_sha256"], "Authorized raw input differs"
    return {"authorization_path":str(Path(authorization_path).resolve()),"authorization_sha256":sha(authorization_path),
            "phase":phase,"group":donor,"original_preparation_preserved":True,"eligible_for_oca":False}


def save_deferred_export(output, checkpoint, n_cells, n_metacells, n_unassigned):
    save_json(output/"native_completion.json",{
        "status":"official_completed_pending_project_export","project_export_completed":False,
        "checkpoint_sha256":sha(output/"checkpoint_manifest.json"),
        "raw_input_sha256":checkpoint["raw_input_sha256"],"official_native_sha256":checkpoint["official_native_sha256"],
        "n_input_cells":n_cells,"n_metacells":n_metacells,"n_unassigned":n_unassigned,
        "next_stage":"resume_export_from_saved_checkpoint","eligible_for_oca":False})


def construct(config,donor,attempt,output,authorization_path=None,native_only=False):
    if authorization_path is None:
        validate_execution_authorization(config,"construct")
    else:
        save_json(output/"execution_authorization_binding.json",
                  validate_run_authorization(config,donor,INPUT_ROOT/donor,authorization_path,"construct"))
    started=time.monotonic()
    state=runtime(config)
    prepared=INPUT_ROOT/donor
    manifest=json.loads((prepared/"input_manifest.json").read_text())
    save_json(output/"input_configuration_binding.json",validate_prepared_config(config,prepared))
    assert manifest["raw_input_sha256"]==sha(prepared/"full_gene_raw_input.h5ad")
    raw=ad.read_h5ad(prepared/"full_gene_raw_input.h5ad")
    assert raw.obs_names.is_unique and raw.var_names.is_unique
    validate_group_metadata(config,donor,raw.obs)
    raw.X=check_counts(raw.X)
    working=raw.copy()
    working.X=working.X.astype(np.float32)
    assert np.array_equal(working.X.data,raw.X.data), "Float32 conversion loses input counts"
    mc.ut.setup_logger(level=getattr(logging,os.getenv("MC2_LOG_LEVEL","INFO")),time=True)
    mc.pl.set_max_parallel_piles(config["parallelism"]["max_parallel_piles"])
    arguments={"exclude_genes":effective_arguments(mc.pl.exclude_genes,config["preprocessing"]["exclude_genes_kwargs"]),
               "mark_lateral_genes":effective_arguments(mc.pl.mark_lateral_genes,{"lateral_gene_names":config["preprocessing"]["lateral_genes"]}),
               "mark_noisy_genes":effective_arguments(mc.pl.mark_noisy_genes,{"noisy_gene_names":config["preprocessing"]["noisy_genes"]}),
               "divide_and_conquer_pipeline":effective_arguments(mc.pl.divide_and_conquer_pipeline,config["construction_kwargs"]),
               "collect_metacells":effective_arguments(mc.pl.collect_metacells,config["collection_kwargs"])}
    save_json(output/"effective_arguments.json",arguments)
    save_json(output/"runtime_before.json",state)
    mc.pl.exclude_genes(working,**config["preprocessing"]["exclude_genes_kwargs"])
    expected_excluded=(np.asarray(raw.X.sum(axis=0)).ravel()==0)|raw.var_names.str.startswith("MT-")
    assert np.array_equal(working.var["excluded_gene"].to_numpy(),expected_excluded)
    working.var.to_csv(output/"full_gene_construction_policy.tsv",sep="\t",index_label="source_gene_symbol")
    assert "excluded_cell" not in working.obs, "Unexpected source cell-exclusion policy"
    working.obs["excluded_cell"]=False  # Explicit documented input for the frozen no-cell-filter policy.
    clean=mc.pl.extract_clean_data(working,name=f"{config['study']}.{donor}.clean")
    assert clean is not None and clean.obs_names.equals(raw.obs_names)
    assert np.all(np.asarray(clean.X.sum(axis=1)).ravel()>0), "Zero usable UMI cell; requires explicit policy review"
    assert "lateral_gene" not in clean.var and "noisy_gene" not in clean.var and "select_gene" not in clean.var
    mc.pl.mark_lateral_genes(clean,lateral_gene_names=config["preprocessing"]["lateral_genes"])
    mc.pl.mark_noisy_genes(clean,noisy_gene_names=config["preprocessing"]["noisy_genes"])
    assert not clean.var["lateral_gene"].any() and not clean.var["noisy_gene"].any()
    print(f"START official MC2 {donor}: {clean.n_obs} cells, {clean.n_vars} clean genes",flush=True)
    mc.pl.divide_and_conquer_pipeline(clean,**config["construction_kwargs"])
    # Persist official membership immediately, independently of collection/project reporting.
    assignments=ad.AnnData(obs=clean.obs.copy(),var=clean.var.copy())
    assignments.uns["eligible_for_oca"]=False
    assignments.uns["checkpoint_semantics"]="official cell assignments and construction gene axis; no expression matrix"
    assignments.write_h5ad(output/"official_cell_assignments.h5ad",compression="gzip")
    checkpoint={"phase":"official_membership_completed_pending_collection","eligible_for_oca":False,
        "donor":donor,"attempt":attempt,"config_sha256":sha(CONFIG_PATH),
        "raw_input_path":str(prepared/"full_gene_raw_input.h5ad"),"raw_input_sha256":manifest["raw_input_sha256"],
        "official_cell_assignments_sha256":sha(output/"official_cell_assignments.h5ad"),
        "runtime":state,"source_commit":config["source_commit"]}
    save_json(output/"membership_checkpoint_manifest.json",checkpoint)
    native=mc.pl.collect_metacells(clean,**config["collection_kwargs"])
    native.write_h5ad(output/"official_native_metacells.h5ad",compression="gzip")
    checkpoint.update(phase="official_completed",official_native_sha256=sha(output/"official_native_metacells.h5ad"),
                      native_phase_elapsed_seconds=time.monotonic()-started,
                      max_rss_kib_self=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      source_status_after=official_state(config))
    save_json(output/"checkpoint_manifest.json",checkpoint)
    print(f"CHECKPOINT official MC2 {donor}: {native.n_obs} metacells saved to {output}",flush=True)
    if native_only:
        save_deferred_export(output,checkpoint,raw.n_obs,native.n_obs,int((clean.obs["metacell"]<0).sum()))
        print("Official construction complete; project export deferred; recover from checkpoint only.",flush=True)
        return
    project=output/"project_exports"
    project.mkdir()
    summary=export_project_outputs(config,donor,attempt,project,raw,clean,native,checkpoint)
    save_json(output/"result_summary.json",summary)


def export_project_outputs(config,donor,attempt,output,raw,clean,native,checkpoint):
    """Metadata/count reporting from already completed official output; no MC2 construction."""
    started=time.monotonic()
    validate_group_metadata(config,donor,raw.obs)
    validate_export_axes(raw,clean,native)
    labels=raw.obs[config["reference_labels"]["source_column"]].astype(object).fillna("").astype(str).to_numpy()
    membership=clean.obs["metacell"].to_numpy(dtype=np.int64)
    assert membership.shape==(raw.n_obs,) and np.all(membership>=-1)
    assigned=membership>=0
    count=native.n_obs
    assert count>0 and np.array_equal(np.unique(membership[assigned]),np.arange(count))
    native_names=native.obs_names.astype(str).to_numpy()
    globals_=[f"{metacell_namespace(config,donor)}::MC2::{config['baseline_id']}::{attempt}::M{i}" for i in range(count)]
    grouping=sparse.csr_matrix((np.ones(assigned.sum(),dtype=np.int64),(membership[assigned],np.flatnonzero(assigned))),shape=(count,raw.n_obs))
    sums=(grouping@raw.X).tocsr()
    cell_counts=np.bincount(membership[assigned],minlength=count)
    assert np.array_equal(cell_counts,native.obs["grouped"].to_numpy())
    input_gene_totals=np.asarray(raw.X.sum(axis=0)).ravel()
    outlier_gene_totals=np.asarray(raw.X[~assigned].sum(axis=0)).ravel()
    assert np.array_equal(np.asarray(sums.sum(axis=0)).ravel()+outlier_gene_totals,input_gene_totals)
    clean_indices=raw.var_names.get_indexer(clean.var_names)
    native_counts=native.layers["total_umis"]
    native_counts=native_counts.toarray() if sparse.issparse(native_counts) else np.asarray(native_counts)
    # MC2 keeps total_umis as float32 (user decision 2026-11-10, review A-6c): entries <= 2^24 must match exactly;
    # above 2^24 a difference is accepted only within the float32 summation bound n_cells_in_MC * 2^-24 * exact.
    exact_clean=sums[:,clean_indices].toarray().astype(np.float64)
    native_diff=np.abs(exact_clean-native_counts)
    native_off=native_diff!=0
    native_bound=cell_counts[:,None].astype(np.float64)*2.0**-24*exact_clean
    assert np.all((exact_clean[native_off]>2**24)&(native_diff[native_off]<=native_bound[native_off])), "Native count sums disagree with full-gene aggregation"
    native_float32_entries=int(native_off.sum())
    fractions=native.X.toarray() if sparse.issparse(native.X) else np.asarray(native.X)
    assert np.isfinite(fractions).all() and (fractions>=0).all() and np.allclose(fractions.sum(axis=1),1,rtol=1e-5,atol=1e-6)
    checked=sorted(set([0,count//2,count-1]))
    for i in checked:
        assert np.array_equal(np.asarray(raw.X[membership==i].sum(axis=0)).ravel(),sums.getrow(i).toarray().ravel())
    invalid=set(config["reference_labels"]["invalid_labels_casefold"])
    invalid_contains=config["reference_labels"]["invalid_label_contains_casefold"]
    valid=np.array([s.casefold() not in invalid and not any(t in s.casefold() for t in invalid_contains) for s in labels])
    known_qc="predicted_doublet" in raw.obs
    if known_qc:
        assert raw.obs["predicted_doublet"].map(lambda value:isinstance(value,(bool,np.bool_))).all(), "Partly unknown doublet QC is unsupported"
        valid &= ~raw.obs["predicted_doublet"].to_numpy(dtype=bool)
    else:
        assert config.get("source_adapter",{}).get("qc_policy")=="preserve_bound_absence", "Missing bound QC absence policy"
        assert raw.uns.get("doublet_QC_status")=="unknown_absent_source_fields", "Missing prepared QC absence evidence"
    rows,type_rows=[],[]
    for i in range(count):
        members=membership==i
        type_counts=collections.Counter(labels[members])
        good=collections.Counter(labels[members&valid])
        dominant,dominant_n=sorted(good.items(),key=lambda p:(-p[1],p[0]))[0] if good else ("",0)
        purity=dominant_n/int(cell_counts[i])
        rows.append({"global_metacell_id":globals_[i],"native_metacell_index":i,"native_metacell_name":native_names[i],
            "pool_id":(f"GSE157827::{donor}::{config['donors'][donor]['sample_ID']}" if config["study"]=="GSE157827" else metacell_namespace(config,donor)),
            "donor_ID":config["donors"][donor].get("donor_ID",donor),"sample_ID":config["donors"][donor]["sample_ID"],
            "disease_original":config["donors"][donor]["disease"],"n_cells":int(cell_counts[i]),"full_gene_total_counts":int(sums.getrow(i).sum()),
            "native_construction_gene_total_umis":float(native.obs.iloc[i]["total_umis"]),"dominant_valid_reference_type":dominant,
            "dominant_valid_reference_n":dominant_n,"reference_purity_all_members":purity,"reference_purity_ge_0_80":purity>=config["reference_labels"]["purity_threshold_inclusive"],
            "invalid_reference_members":int((members&~valid).sum()),"reference_provenance":config["reference_labels"]["provenance"],
            "eligible_for_oca":False,"status":"technical_pilot_pending_combined_qc"})
        if not known_qc:
            rows[-1].update(label_only_dominant_reference_type=dominant,label_only_dominant_reference_n=dominant_n,
                label_only_purity_all_members=purity,label_only_ge_0_80=purity>=config["reference_labels"]["purity_threshold_inclusive"],
                label_only_invalid_reference_members=int((members&~valid).sum()),
                dominant_valid_reference_type="",dominant_valid_reference_n=np.nan,
                reference_purity_all_members=np.nan,reference_purity_ge_0_80=np.nan,invalid_reference_members=np.nan,
                reference_qc_status="not_evaluable_missing_doublet_evidence",doublet_QC_status="unknown_absent",
                status="technical_pilot_reference_QC_not_evaluable")
        type_rows.extend({"global_metacell_id":globals_[i],"type_original":t,"n_cells":n} for t,n in sorted(type_counts.items()))
    mcmeta=pd.DataFrame(rows).set_index("global_metacell_id")
    diagnosis=diagnosis_metadata(raw.obs,config,donor,INPUT_ROOT/donor)
    for field,value in diagnosis.items():
        mcmeta[field]=value
    members=raw.obs.copy()
    members["native_metacell_index"]=membership
    members["global_metacell_id"]=[globals_[i] if i>=0 else "" for i in membership]
    members["native_metacell_name"]=[native_names[i] if i>=0 else "Outliers" for i in membership]
    members["assignment_status"]=np.where(assigned,"assigned","unassigned_final_outlier")
    members["eligible_for_oca"]=False
    for col in clean.obs:
        if col not in raw.obs:
            members["native_"+col]=clean.obs[col].to_numpy()
    members.to_csv(output/"membership_and_cell_metadata.tsv",sep="\t",index_label="source_cell_id")
    mcmeta.to_csv(output/"metacell_metadata_qc.tsv",sep="\t")
    pd.DataFrame(type_rows).to_csv(output/"metacell_reference_type_counts.tsv",sep="\t",index=False)
    clean.var.to_csv(output/"construction_gene_annotations.tsv",sep="\t",index_label="source_gene_symbol")
    full=ad.AnnData(X=sums,obs=mcmeta.copy(),var=raw.var.copy())
    full.uns["counts_semantics"]="int64 sums of original local input counts over assigned members; complete original gene axis"
    full.uns["eligible_for_oca"]=False
    full.uns["config_sha256"]=sha(CONFIG_PATH)
    full.uns["diagnosis_provenance"]=diagnosis
    if not known_qc:
        full.uns["doublet_QC_status"]="unknown_absent_source_fields"
        full.uns["reference_QC_status"]="not_evaluable_missing_doublet_evidence"
    full.write_h5ad(output/"full_gene_raw_sums.h5ad",compression="gzip")
    export_saved_metadata(INPUT_ROOT/donor, output, output/"organized_metadata", config["study"])
    summary={"status":"technical_pilot_completed_pending_combined_qc","donor":donor,"eligible_for_oca":False,
        "project_export_directory":str(output),
        "n_input_cells":raw.n_obs,"n_input_genes":raw.n_vars,"n_construction_genes":clean.n_vars,"n_metacells":count,
        "n_assigned":int(assigned.sum()),"n_unassigned":int((~assigned).sum()),"coverage":float(assigned.mean()),
        "n_metacells_reference_purity_ge_0_80":int(mcmeta["reference_purity_ge_0_80"].sum()) if known_qc else None,
        "n_cells_in_purity_pass_metacells":int(mcmeta.loc[mcmeta["reference_purity_ge_0_80"],"n_cells"].sum()) if known_qc else None,
        "metacell_n_cells_quantiles":np.quantile(cell_counts,[0,.25,.5,.75,1]).tolist(),"mean_metacell_n_cells":float(cell_counts.mean()),
        "full_gene_count_conservation":True,"all_native_counts_match_raw_aggregation":native_float32_entries==0,"native_entries_within_float32_bound_not_exact":native_float32_entries,"direct_member_sum_spotchecks_metacells":checked,
        "full_gene_input_counts":int(input_gene_totals.sum()),"full_gene_assigned_counts":int(sums.sum()),"full_gene_outlier_counts":int(outlier_gene_totals.sum()),
        "native_phase_elapsed_seconds":checkpoint["native_phase_elapsed_seconds"],
        "postprocess_elapsed_seconds":time.monotonic()-started,
        "elapsed_seconds":checkpoint["native_phase_elapsed_seconds"]+time.monotonic()-started,
        "max_rss_kib_self":max(checkpoint["max_rss_kib_self"],resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "config_sha256":sha(CONFIG_PATH),"adapter_sha256":sha(__file__),"source_status_after":official_state(config)}
    if not known_qc:
        summary.update(reference_qc_status="not_evaluable_missing_doublet_evidence",n_unknown_doublet_cells=raw.n_obs,
            n_metacells_label_only_ge_0_80=int(mcmeta["label_only_ge_0_80"].sum()))
    save_json(output/"result_summary.json",summary)
    print(json.dumps({k:v for k,v in summary.items() if k!="source_status_after"}),flush=True)
    return summary


def resume_export(config,donor,attempt,output,export_name,authorization_path=None):
    if authorization_path is None:
        validate_execution_authorization(config,"export")
    else:
        save_json(output/(export_name+"_authorization_binding.json"),
                  validate_run_authorization(config,donor,INPUT_ROOT/donor,authorization_path,"export"))
    runtime(config)
    checkpoint=json.loads((output/"checkpoint_manifest.json").read_text())
    assert checkpoint["phase"]=="official_completed" and checkpoint["donor"]==donor
    assert checkpoint["config_sha256"]==sha(CONFIG_PATH)
    assert Path(checkpoint["raw_input_path"]).resolve() == (INPUT_ROOT/donor/"full_gene_raw_input.h5ad").resolve(), "Export input root differs from checkpoint"
    validate_prepared_config(config,INPUT_ROOT/donor)
    assert checkpoint["raw_input_sha256"]==sha(checkpoint["raw_input_path"])
    assert checkpoint["official_cell_assignments_sha256"]==sha(output/"official_cell_assignments.h5ad")
    assert checkpoint["official_native_sha256"]==sha(output/"official_native_metacells.h5ad")
    raw=ad.read_h5ad(checkpoint["raw_input_path"])
    clean=ad.read_h5ad(output/"official_cell_assignments.h5ad")
    native=ad.read_h5ad(output/"official_native_metacells.h5ad")
    project=output/export_name
    project.mkdir(exist_ok=False)
    summary=export_project_outputs(config,donor,attempt,project,raw,clean,native,checkpoint)
    save_json(output/"result_summary.json",summary)


def main():
    global CONFIG_PATH, INPUT_ROOT, OUTPUT_ROOT
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["prepare","construct","export"])
    parser.add_argument("donor")
    parser.add_argument("attempt",nargs="?",default="attempt01")
    parser.add_argument("--export-name",default="project_exports_retry01")
    parser.add_argument("--config",type=Path,default=ROOT/"config.json")
    parser.add_argument("--input-root",type=Path,help="Prepared input root; historical default preserved")
    parser.add_argument("--output-root",type=Path,help="Construction run root; historical default preserved")
    parser.add_argument("--run-authorization",type=Path,help="Hash-bound later user authorization; preserve original preparation")
    parser.add_argument("--native-only",action="store_true",help="Save official membership/native checkpoint and defer project export")
    args=parser.parse_args()
    CONFIG_PATH=args.config.resolve()
    config=json.loads(CONFIG_PATH.read_text())
    assert not args.native_only or args.phase=="construct"
    assert args.run_authorization is None or args.phase in ("construct","export")
    INPUT_ROOT,OUTPUT_ROOT=resolve_data_roots(config,args.input_root,args.output_root)
    assert args.donor in config["donors"]
    assert args.donor and all(c.isalnum() or c in "_-" for c in args.donor), "Unsafe group path component"
    assert args.attempt and all(c.isalnum() or c in "_-" for c in args.attempt)
    assert args.export_name and all(c.isalnum() or c in "_-" for c in args.export_name)
    output=INPUT_ROOT/args.donor if args.phase=="prepare" else OUTPUT_ROOT/args.donor/args.attempt
    if args.phase=="export":
        assert output.is_dir() and not (output/"result_summary.json").exists()
    else:
        output.mkdir(parents=True,exist_ok=False)  # Never replace an existing input/run or failed attempt.
        save_json(output/"config_snapshot.json",config)
        shutil.copyfile(__file__,output/"run_mc2_pilot_snapshot.py")
        shutil.copyfile(ROOT.parent/"metadata_export.py",output/"metadata_export_snapshot.py")
    try:
        if args.phase=="prepare":
            dispatch_prepare(config,args.donor,output)
        elif args.phase=="construct":
            construct(config,args.donor,args.attempt,output,args.run_authorization,args.native_only)
        else:
            resume_export(config,args.donor,args.attempt,output,args.export_name,args.run_authorization)
    except BaseException as error:
        failure_name="failure.json" if args.phase!="export" else args.export_name+"_failure.json"
        save_json(output/failure_name,{"status":"failed","phase":args.phase,"donor":args.donor,"exception":repr(error),"traceback":traceback.format_exc(),"eligible_for_oca":False})
        raise


if __name__=="__main__":
    main()
