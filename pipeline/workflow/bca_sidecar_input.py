"""Input-layout adapter: BrainCellAtlas h5ad + the user-verified per-cell correction table (sidecar).

Format `bca_sidecar_rows_v1`. Source h5ad files are read-only (BrainCellAtlas raw data); identity,
disease, region and assay come ONLY from a sha-bound, manually audited correction table (sidecar; not
included in this repository), never from the original obs donor/disease fields. This module
selects the bound rows, re-checks that they are exactly the legal group (include==True, not AT8-sorted, same
corrected key), verifies raw integer counts and writes the same prepared-input contract as
census_partition_input.py. It does not filter cells, add/remove genes or implement any metacell method.
"""
import json
import os
import shutil
from pathlib import Path
from urllib.parse import quote

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

KEY_FIELDS = ("dataset_id", "donor_id_fixed", "sample_id_fixed", "disease_fixed", "region", "seq_tech_fixed")
SIDECAR_OBS = {"dataset_id": "dataset_id", "donor_id": "donor_id_fixed", "sample_id": "sample_id_fixed",
               "disease": "disease_fixed", "tissue": "region", "assay": "seq_tech_fixed", "development_stage": "age_fixed",
               "cell_type": "cell_type_author", "disease_group": "disease_group", "disease_detail": "disease_detail",
               "life_stage": "life_stage", "bca_fix_ids": "fix_ids", "bca_flags": "flags"}


CSR_CACHE = Path(os.environ.get("BCA_CSR_CACHE", "CSR_CACHE.tsv"))


def _enc(node):
    v = node.attrs.get("encoding-type", "")
    return v.decode() if isinstance(v, bytes) else str(v)


def _csr_cache(path, before, node, loc, adapter):
    """CSR copy of a CSC count matrix, verified against the source when written (nnz, row/col sums, ordering).
    Bound here to the exact source version (size, mtime, inode) and to its own recorded file version."""
    assert loc == "X", "CSR cache only covers X"
    m = pd.read_csv(CSR_CACHE, sep="\t", dtype=str, keep_default_na=False)
    m = m[m.source_realpath.eq(before["realpath"])]
    assert len(m) == 1, f"No CSR cache for CSC source {path}"
    c = m.iloc[0].to_dict()
    for k in ("size_bytes", "mtime_ns", "inode"):
        assert int(c["source_" + k]) == int(before[k]), f"CSR cache built from another source version: {k}"
    cs = Path(c["cache_path"]).stat()
    assert (cs.st_size, cs.st_mtime_ns, cs.st_ino) == (int(c["cache_size_bytes"]), int(c["cache_mtime_ns"]), int(c["cache_inode"])), \
        "CSR cache file changed since verification"
    with h5py.File(c["cache_path"], "r") as cf:
        assert tuple(map(int, cf["X"].attrs["shape"])) == tuple(map(int, node.attrs["shape"]))
        assert int(cf["X/indptr"][-1]) == int(node["indptr"][-1]) == int(c["nnz"])
    return c


def _table(record, adapter):
    assert adapter.sha(record["path"]) == record["sha256"], f"Bound table drift: {record['path']}"
    return pd.read_csv(record["path"], sep="\t", dtype=str, keep_default_na=False)


def prepare_bca_sidecar_rows(config, group, output, adapter):
    options = config["source_adapter"]
    assert options["format"] == "bca_sidecar_rows_v1"
    state = adapter.runtime(config)
    binding = adapter.validate_source_binding(options["source_binding"])
    manifest = json.loads(Path(binding["selection_manifest_path"]).read_text())
    assert manifest["status"] == "ready_for_preparation" and not manifest.get("blocking_issues", [])
    assert manifest["format"] == "bca_sidecar_rows_v1"
    selected = [g for g in manifest["selected_groups"] if g["group_id"] == group and g["study_id"] == config["study"]]
    assert len(selected) == 1, "Group not in approved manifest"
    selected = selected[0]
    assert selected["status"] == "buildable"
    cfg_group = config["donors"][group]
    assert cfg_group["donor_ID"] == selected["donor_id"] and cfg_group["sample_ID"] == selected["sample_id"]
    assert cfg_group["disease"] == selected["official_diagnosis"]
    members = _table(selected["members"], adapter)
    assert len(members) == cfg_group["expected_cells"] == selected["expected_n_cells"], "Selected member count differs"
    assert not members.duplicated(["rel_path", "row"]).any() and not members.cell_uid.duplicated().any()
    files = {f["rel_path"]: f for f in selected["files"]}
    assert set(members.rel_path) == set(files) and len(files) == 1, "v1: one source file per group"
    rel = next(iter(files)); bound = files[rel]
    path = Path(bound["path"])
    before = adapter.file_stat(path)
    for key in ("realpath", "size_bytes", "mtime_ns", "inode"):
        assert before[key] == bound[key], f"Source version drift: {key} {path}"
    sc_rec = bound["sidecar"]
    assert adapter.sha(sc_rec["path"]) == sc_rec["sha256"], "Sidecar (correction table) changed"
    # TSV export of the parquet sidecar (same rows/values; the pipeline env has no parquet engine); both sha-bound
    sc = pd.read_csv(sc_rec["path"], sep="\t", dtype=str, keep_default_na=False, index_col=0)
    assert sc.index.name == "obs_name" and sc_rec.get("parquet_sha256"), "Sidecar export lacks its parquet binding"
    rows = members.row.astype(np.int64).to_numpy()
    assert np.all(np.diff(rows) > 0)
    with h5py.File(path, "r") as f:
        source_obs = adapter.dataframe(f["obs"])
        var = adapter.dataframe(f["var"])
        assert sc.index.equals(source_obs.index.astype(str)), "Sidecar rows differ from source obs_names"
        # Complete-group check on the CORRECTED fields: bound rows == every included, non-AT8 cell with this key.
        assert sc["include"].isin(["True", "False"]).all(), "Unresolved include flag"
        mask = sc["include"].eq("True").to_numpy() & ~sc["flags"].str.contains("AT8-sorted").to_numpy()
        for field in KEY_FIELDS:
            mask &= sc[field].astype(str).eq(selected["boundary"][field]).to_numpy()
        assert np.array_equal(np.flatnonzero(mask), rows), "Bound members are not the complete corrected group"
        loc = bound["counts_location"]
        node = f[loc] if "/" not in loc else f[loc.split("/")[0]][loc.split("/", 1)[1]]
        cache = None
        if _enc(node) == "csc_matrix":  # same entries re-laid out as CSR once (csr_cache.py), bound to this source version
            cache = _csr_cache(path, before, node, loc, adapter)
            with h5py.File(cache["cache_path"], "r") as cf:
                counts = adapter.check_counts(adapter.read_count_rows(cf["X"], rows))
            assert adapter.file_stat(Path(cache["cache_path"]))["mtime_ns"] == int(cache["cache_mtime_ns"])
        else:
            counts = adapter.check_counts(adapter.read_count_rows(node, rows))  # raw integer, nonnegative, finite
        assert counts.shape == (len(rows), len(var))
    assert adapter.file_stat(path) == before, "Source changed during read"
    obs = source_obs.iloc[rows].copy()
    uid = members.cell_uid.tolist()
    assert [f"n:{x}" for x in obs.index] == uid, "Cell name/member uid mismatch"
    corr = sc.iloc[rows]
    for dest, field in SIDECAR_OBS.items():  # corrected values win; originals kept under source_original__*
        if dest in obs and "source_original__" + dest not in obs:
            obs["source_original__" + dest] = obs[dest].astype(object).to_numpy()
        obs[dest] = corr[field].astype(str).to_numpy()
    obs["tissue_general"] = "brain"                       # BrainCellAtlas = brain atlas (organ never null)
    obs["tissue_type"] = selected["boundary"]["tissue_type"]
    obs["suspension_type"] = selected["boundary"]["suspension_type"]
    if selected.get("sex_field"):
        obs["sex"] = obs[selected["sex_field"]].astype(str)
    obs.insert(0, "source_original_obs_name", obs.index.astype(str))
    obs.index = pd.Index(uid, name=None)
    obs["audit_source_file"] = str(path)
    obs["audit_source_row"] = rows
    original_var_columns = var.columns.tolist()
    var["audit_source_gene_id"] = var.index.astype(str).to_numpy()
    assert var.index.is_unique, "Gene symbols not unique in source axis"
    var["ens"] = var.index.astype(str).to_numpy()  # symbol-only axis: no stable ID available; recorded, not invented
    totals = np.asarray(counts.sum(axis=1)).ravel()
    obs["audit_current_axis_counts"] = totals
    tc = pd.to_numeric(obs["total_counts"], errors="coerce").to_numpy(float) if "total_counts" in obs else np.full(len(obs), np.nan)
    known = np.isfinite(tc)
    total_match = int(np.sum(totals[known].astype(float) == tc[known]))
    normalization = {"dataset_id": selected["study_id"], "donor_ID": selected["donor_id"],
                     "sample_ID": selected["sample_id"], "disease": selected["official_diagnosis"]}
    original_fields = [c for c in obs.columns if not c.startswith("audit_")]
    changes = {}
    for field, value in normalization.items():
        present = field in obs
        if present and "source_original__" + field not in obs:  # keep the true source value saved above, never the corrected one
            obs["source_original__" + field] = obs[field].copy()
        obs[field] = value
        changes[field] = {"source_present": present, "normalized_value": value, "evidence": "bound sidecar group key"}
    adapter.validate_group_metadata(config, group, obs)
    obs["audit_global_cell_id"] = [adapter.metacell_namespace(config, group) + "::" + quote(v, safe="") for v in obs.index]
    assert obs.audit_global_cell_id.is_unique
    depth_record = {"mode": "current_axis_sum_only", "local_n_genes": len(var),
                    "rows_with_obs_total_counts": int(known.sum()), "rows_equal_obs_total_counts": total_match,
                    "note": "BCA files carry no Census raw_sum; obs total_counts (if any) is recorded, not used as a gate "
                            "because its gene filter is undocumented",
                    "counts_location": bound["counts_location"],
                    "counts_read_from": "source" if cache is None else {"csr_cache_of_csc_source": cache["cache_path"],
                        "cache_sha256": cache["cache_sha256"], "verified": cache["verified"]}}
    # Some BCA obs columns mix numbers/bools and strings or hold missing values in object columns (e.g. Age, lib,
    # doublet); h5ad cannot store those. Such source metadata columns are written as categorical text (missing kept
    # missing); recorded, values not otherwise changed.
    stringified = []
    for c in obs.columns:
        if obs[c].dtype == object and not (obs[c].map(lambda x: isinstance(x, str)).all()):
            obs[c] = pd.Categorical([None if (x is None or (isinstance(x, float) and np.isnan(x))) else str(x) for x in obs[c]])
            stringified.append(c)
    depth_record["obs_columns_written_as_text_mixed_types"] = stringified
    raw = ad.AnnData(X=counts, obs=obs, var=var)
    raw.uns["counts_semantics"] = f"lossless int64 original selected raw counts ({bound['counts_location']}) from a BrainCellAtlas h5ad"
    raw.uns["eligible_for_oca"] = False
    raw.uns["input_axis_semantics"] = "source gene-symbol axis of this file; not harmonised across BCA files"
    raw.uns["count_depth_provenance_json"] = json.dumps(depth_record)
    raw.uns["doublet_QC_status"] = "source_predicted_doublet_retained_not_filtered" if "predicted_doublet" in obs else "unknown_absent_source_fields"
    raw.uns["sample_boundary_status"] = "sample from the corrected sidecar (sample_id_fixed)"
    raw.write_h5ad(output / "full_gene_raw_input.h5ad", compression="gzip")
    raw.obs.to_csv(output / "cell_metadata.tsv", sep="\t", index_label="source_cell_id")
    raw.obs.isna().to_csv(output / "cell_metadata_missingness.tsv", sep="\t", index_label="source_cell_id")
    raw.var.to_csv(output / "gene_metadata.tsv", sep="\t", index_label="source_gene_symbol")
    reread = ad.read_h5ad(output / "full_gene_raw_input.h5ad", backed="r")
    assert reread.obs_names.equals(obs.index) and reread.var_names.equals(var.index)
    reread.file.close()
    shutil.copyfile(__file__, output / "bca_sidecar_input_snapshot.py")
    provenance = {"normalization": changes, "sidecar": sc_rec, "source_obs_columns": original_fields,
                  "source_var_columns": original_var_columns, "stable_gene_ID_source": "none_symbol_index_only",
                  "qc_policy": "preserve_bound_absence", "doublet_status": raw.uns["doublet_QC_status"],
                  "sample_boundary_status": raw.uns["sample_boundary_status"], "count_depth_semantics": depth_record}
    adapter.save_json(output / "normalization_provenance.json", provenance)
    adapter.save_json(output / "count_depth_validation.json", depth_record)
    adapter.save_json(output / "qc_evidence_status.json", {"status": raw.uns["doublet_QC_status"], "unknown_cells": raw.n_obs,
        "cells_filtered": 0, "metacell_purity_status": "not_computed_preparation_only", "formal_purity_gate_evaluable": False,
        "formal_purity_gate_passed": None, "eligible_for_oca": False})
    record = {"status": "input_prepared", "donor": group, "n_cells": raw.n_obs, "n_genes": raw.n_vars, "nnz": int(raw.X.nnz),
              "total_counts": int(counts.sum()), "source_binding": binding, "sources": [{**before, "rel_path": rel,
              "selected_rows": int(len(rows)), "sidecar": sc_rec}],
              "all_selected_rows_integer_nonnegative_finite": True,
              "all_row_totals_match_metadata": None,
              "complete_selected_groups_verified": True, "qc_vector_bound_to_source_metadata": None,
              "retained_predicted_doublet_true": int(obs["predicted_doublet"].astype(str).str.lower().eq("true").sum()) if "predicted_doublet" in obs else None,
              "unknown_doublet_status_cells": None if "predicted_doublet" in obs else raw.n_obs,
              "primary_identity": {k: v for k, v in selected.items() if k not in ("members", "files")},
              "runtime": state, "input_adapter_sha256": adapter.sha(__file__),
              "raw_input_sha256": adapter.sha(output / "full_gene_raw_input.h5ad"),
              "normalization_provenance_sha256": adapter.sha(output / "normalization_provenance.json"),
              "construction_authorized": manifest.get("construction_authorized", False), "eligible_for_oca": False}
    adapter.save_json(output / "input_manifest.json", record)
    print(json.dumps({k: record[k] for k in ("status", "donor", "n_cells", "n_genes", "total_counts")}), flush=True)
