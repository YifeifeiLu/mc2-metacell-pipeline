"""Input-layout adapter: one legal group spread over several Census-schema partition H5ADs.

Format `census_partition_rows_v1`. Source files are CELLxGENE Census exports
(read-only) cut into <=50k-row partitions; a donor/tissue group
can span several files on one shared gene axis. This module only selects the bound rows,
verifies them and writes the same prepared-input contract as `selected_h5ad_csr_v1`. It does
not filter cells, add/remove genes, or implement any metacell method.
"""
import hashlib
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

def local_mirror(path, bound_stat):
    """Verified node-local copy staged by stage_partition_mirror.py (I/O only). Returns (read_path, record).

    Used only when CENSUS_PARTITION_MIRROR is set and the marker binds the copy to the exact bound source stat.
    Otherwise the bound source path is read, unchanged behaviour.
    """
    root = os.environ.get("CENSUS_PARTITION_MIRROR")
    if not root:
        return path, None
    key = hashlib.sha256(str(Path(path).resolve()).encode()).hexdigest()[:24]
    copy, marker = Path(root) / key / Path(path).name, Path(root) / key / "MIRROR_MARKER.json"
    if not marker.exists() or not copy.exists():
        return path, {"mirror": "absent_read_source"}
    m = json.loads(marker.read_text())
    want = {k: bound_stat[k] for k in ("realpath", "size_bytes", "mtime_ns", "inode")}
    if m["source_stat"] != want or copy.stat().st_size != want["size_bytes"]:
        return path, {"mirror": "stale_read_source"}
    return copy, {"mirror": "verified_local_copy", "copy": str(copy), "sha256": m["sha256"], "marker": str(marker)}


def _reader_mode():
    """'reference' (run_mc2_pilot readers, default) or 'fast' (census_fast_readers, verified equal)."""
    mode = os.environ.get("CENSUS_READER", "reference")
    assert mode in ("reference", "fast"), f"Unknown CENSUS_READER {mode}"
    return mode


def _load_fast():
    import importlib.util
    spec = importlib.util.spec_from_file_location("census_fast_readers", Path(__file__).with_name("census_fast_readers.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BOUNDARY_FIELDS = ("dataset_id", "donor_id", "tissue", "tissue_type", "assay", "suspension_type", "disease")


def _table(record, adapter):
    assert adapter.sha(record["path"]) == record["sha256"], f"Bound table drift: {record['path']}"
    return pd.read_csv(record["path"], sep="\t", dtype=str, keep_default_na=False)


def prepare_census_partition_rows(config, group, output, adapter):
    options = config["source_adapter"]
    assert options["format"] == "census_partition_rows_v1"
    state = adapter.runtime(config)
    binding = adapter.validate_source_binding(options["source_binding"])
    manifest = json.loads(Path(binding["selection_manifest_path"]).read_text())
    assert manifest["status"] == "ready_for_preparation" and not manifest.get("blocking_issues", [])
    assert manifest["format"] == "census_partition_rows_v1"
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
    assert set(members.rel_path) == set(files), "Member files differ from bound files"

    reader = _reader_mode()
    fast = _load_fast() if reader == "fast" else None
    blocks, metas, source_records, totals_checks = [], [], [], []
    float32_rows = []
    ref_var = ref_axis = ref_var_sig = None
    for rel in sorted(files):
        bound = files[rel]
        path = Path(bound["path"])
        before = adapter.file_stat(path)
        for key in ("realpath", "size_bytes", "mtime_ns", "inode"):
            assert before[key] == bound[key], f"Source version drift: {key} {path}"
        sub = members.loc[members.rel_path == rel]
        rows = sub.row.astype(np.int64).to_numpy()
        assert np.all(np.diff(rows) > 0)
        read_path, mirror = local_mirror(path, before)
        with h5py.File(read_path, "r") as f:
          if fast is None:
              source_obs = adapter.dataframe(f["obs"])
              var = adapter.dataframe(f["var"])
              override = options.get("source_override")
              if override:  # evidence-bound field mapping from the approved source config (absent => unchanged)
                  assert adapter.sha(override["path"]) == override["sha256"], "Source override config changed"
                  ov = json.loads(Path(override["path"]).read_text())
                  assert adapter.sha(ov["evidence"]["path"]) == ov["evidence"]["sha256"], "Source override evidence changed"
                  for dest, field in ov.get("field_map", {}).items():
                      assert dest not in source_obs and field in source_obs, f"Override field mapping invalid: {dest}<-{field}"
                      source_obs[dest] = source_obs[field]
                  for dest, value in ov.get("constant_fields", {}).items():
                      assert dest not in source_obs, f"Override would replace existing field {dest}"
                      source_obs[dest] = value
              # Complete-group check: the bound rows are exactly the rows matching every boundary value.
              mask = np.ones(len(source_obs), dtype=bool)
              for field in BOUNDARY_FIELDS:
                  assert field in source_obs, f"Missing boundary field {field}"
                  mask &= source_obs[field].astype(object).eq(selected["boundary"][field]).fillna(False).to_numpy()
              primary = source_obs["is_primary_data"].astype(str).str.lower().eq("true").to_numpy()
              assert not (mask & ~primary).any(), "Non-primary rows inside a bound group"
              assert np.array_equal(np.flatnonzero(mask), rows), "Bound members are not the complete legal group in this file"
              obs = source_obs.iloc[rows].copy()
              assert f["X"].attrs["encoding-type"] in ("csr_matrix", b"csr_matrix"), "Only CSR partitions are supported"
              counts = adapter.check_counts(adapter.read_count_rows(f["X"], rows))
              assert counts.shape == (len(rows), len(var))
          else:  # verified-equal fast readers (census_fast_readers); same checks, same outputs
            fobs = f["obs"]
            idx_key = fobs.attrs.get("_index", "_index"); idx_key = idx_key.decode() if isinstance(idx_key, bytes) else idx_key
            n_obs = fobs[idx_key].shape[0]
            vsig = fast.raw_signature(f["var"])
            if ref_var is not None and vsig == ref_var_sig:
                var = ref_var  # stored bytes identical to the first partition => identical decoded gene axis
            else:
                var = adapter.dataframe(f["var"])
            obs = fast.obs_rows(fobs, rows)
            override = options.get("source_override")
            mapped, constants = {}, {}
            if override:
                assert adapter.sha(override["path"]) == override["sha256"], "Source override config changed"
                ov = json.loads(Path(override["path"]).read_text())
                assert adapter.sha(ov["evidence"]["path"]) == ov["evidence"]["sha256"], "Source override evidence changed"
                for dest, field in ov.get("field_map", {}).items():
                    assert dest not in obs and field in obs, f"Override field mapping invalid: {dest}<-{field}"
                    obs[dest] = obs[field]; mapped[dest] = field
                for dest, value in ov.get("constant_fields", {}).items():
                    assert dest not in obs, f"Override would replace existing field {dest}"
                    obs[dest] = value; constants[dest] = value
            mask = np.ones(n_obs, dtype=bool)
            for field in BOUNDARY_FIELDS:
                want = selected["boundary"][field]
                assert field in obs, f"Missing boundary field {field}"
                if field in constants:
                    mask &= np.full(n_obs, constants[field] == want)
                else:
                    mask &= fast.column_predicate(fobs, mapped.get(field, field), lambda v, w=want: v is not None and v == w)
            if "is_primary_data" in constants:
                primary = np.full(n_obs, str(constants["is_primary_data"]).lower() == "true")
            else:
                primary = fast.column_predicate(fobs, "is_primary_data", lambda v: str(v).lower() == "true")
            assert not (mask & ~primary).any(), "Non-primary rows inside a bound group"
            assert np.array_equal(np.flatnonzero(mask), rows), "Bound members are not the complete legal group in this file"
            assert f["X"].attrs["encoding-type"] in ("csr_matrix", b"csr_matrix"), "Only CSR partitions are supported"
            counts = adapter.check_counts(fast.read_count_rows_coalesced(f["X"], rows))
            assert counts.shape == (len(rows), len(var))
        assert adapter.file_stat(path) == before, "Source changed during read"
        if fast is not None and ref_var is not None and var is ref_var:
            axis = ref_axis  # same stored bytes as the first partition (raw_signature), so same axis hash
        else:
            axis = hashlib.sha256(json.dumps({"index": var.index.tolist(),
                                              "columns": {c: var[c].astype(str).tolist() for c in var.columns}}).encode()).hexdigest()
        if ref_var is None:
            ref_var, ref_axis = var, axis
            ref_var_sig = vsig if fast is not None else None
        else:
            assert axis == ref_axis, "Gene axis differs across partitions"
        totals = np.asarray(counts.sum(axis=1)).ravel()
        raw_sum = pd.to_numeric(obs["raw_sum"], errors="coerce").to_numpy(dtype=float) if "raw_sum" in obs else np.full(len(obs), np.nan)
        known = np.isfinite(raw_sum)
        # Census raw_sum is a float32 accumulation: rows whose exact integer
        # total is <= 2^24 must match exactly; above 2^24 a difference is accepted only within the float32 summation
        # bound |diff| <= nnz_row * 2^-24 * exact. Anything else still stops the group.
        exact = totals.astype(np.float64)
        diff = np.abs(exact - raw_sum)
        off = known & (diff != 0)
        bound = np.diff(counts.indptr).astype(np.float64) * 2.0 ** -24 * exact
        assert np.all((exact[off] > 2 ** 24) & (diff[off] <= bound[off])), "Full selected counts disagree with Census raw_sum"
        float32_rows.append((int(off.sum()), float(diff[off].max()) if off.any() else 0.0))
        totals_checks.append((int(known.sum()), int((~known).sum())))
        uid = sub.cell_uid.tolist()
        if uid[0].startswith("j:"):
            assert [f"j:{int(x)}" for x in obs["soma_joinid"]] == uid, "soma_joinid/member uid mismatch"
        else:
            assert [f"n:{x}" for x in obs.index] == uid, "Cell name/member uid mismatch"
        obs.insert(0, "source_original_obs_name", obs.index.astype(str))
        obs.index = pd.Index(uid, name=None)
        obs["audit_source_file"] = str(path)
        obs["audit_source_row"] = rows
        blocks.append(counts)
        metas.append(obs)
        source_records.append({**before, "rel_path": rel, "selected_rows": int(len(rows)), "reader": reader,
                               **({"read_via": mirror} if mirror else {})})

    counts = sparse.vstack(blocks, format="csr")
    obs = pd.concat(metas, axis=0)
    assert obs.index.is_unique and len(obs) == len(members)
    var = ref_var.copy()
    original_var_columns = var.columns.tolist()
    var["audit_source_gene_id"] = var.index.astype(str).to_numpy()
    if "feature_id" in var:  # Census axis: stable Ensembl IDs, symbols as the MC2 gene names
        assert var.feature_id.is_unique and var.feature_id.ne("").all()
        var["ens"] = var.feature_id.astype(str).to_numpy()
        var.index = ad.utils.make_index_unique(pd.Index(var.feature_name.astype(str).to_numpy()))
        stable = "feature_id"
    else:  # symbol-only axis: no stable ID available; recorded, not invented
        assert var.index.is_unique
        var["ens"] = var.index.astype(str).to_numpy()
        stable = "none_symbol_index_only"
    totals = np.asarray(counts.sum(axis=1)).ravel()
    obs["audit_current_axis_counts"] = totals
    normalization = {"dataset_id": selected["study_id"], "donor_ID": selected["donor_id"],
                     "sample_ID": selected["sample_id"], "disease": selected["official_diagnosis"]}
    original_fields = [c for c in obs.columns if not c.startswith("audit_")]
    changes = {}
    for field, value in normalization.items():
        present = field in obs
        if present:
            obs["source_original__" + field] = obs[field].copy()
        obs[field] = value
        changes[field] = {"source_present": present, "normalized_value": value, "evidence": "bound selected_groups entry"}
    for field, value in options.get("boundary_fields", {}).items():
        assert obs[field].astype(object).eq(value).all(), f"Boundary field {field} differs"
    adapter.validate_group_metadata(config, group, obs)
    obs["audit_global_cell_id"] = [adapter.metacell_namespace(config, group) + "::" + quote(v, safe="") for v in obs.index]
    assert obs.audit_global_cell_id.is_unique
    depth_record = {"mode": "census_raw_sum_same_axis", "rows_checked_against_raw_sum": sum(a for a, _ in totals_checks),
                    "rows_without_numeric_raw_sum": sum(b for _, b in totals_checks), "local_n_genes": len(var),
                    "rows_raw_sum_within_float32_bound_not_exact": sum(a for a, _ in float32_rows),
                    "max_abs_diff_float32_rows": max([b for _, b in float32_rows], default=0.0),
                    "unmeasured_genes_note": "Census unified axis; genes not measured by the dataset are stored as zero and are removed by official exclude_genes when all-zero in the group",
                    "absent_genes_filled_with_zero": "upstream_census_axis"}
    raw = ad.AnnData(X=counts, obs=obs, var=var)
    raw.uns["counts_semantics"] = "lossless int64 original selected raw counts from Census partitions; complete exported gene axis"
    raw.uns["eligible_for_oca"] = False
    raw.uns["input_axis_semantics"] = depth_record["unmeasured_genes_note"]
    raw.uns["count_depth_provenance_json"] = json.dumps(depth_record)
    raw.uns["doublet_QC_status"] = "unknown_absent_source_fields"
    raw.uns["sample_boundary_status"] = "unverified_no_sample_field_in_census_schema"
    raw.write_h5ad(output / "full_gene_raw_input.h5ad", compression="gzip")
    raw.obs.to_csv(output / "cell_metadata.tsv", sep="\t", index_label="source_cell_id")
    raw.obs.isna().to_csv(output / "cell_metadata_missingness.tsv", sep="\t", index_label="source_cell_id")
    raw.var.to_csv(output / "gene_metadata.tsv", sep="\t", index_label="source_gene_symbol")
    reread = ad.read_h5ad(output / "full_gene_raw_input.h5ad", backed="r")
    assert reread.obs_names.equals(obs.index) and reread.var_names.equals(var.index)
    for field in obs:
        assert reread.obs[field].astype(object).equals(obs[field].astype(object)), f"H5AD metadata roundtrip drift: {field}"
    reread.file.close()
    shutil.copyfile(__file__, output / "census_partition_input_snapshot.py")
    provenance = {"normalization": changes, "source_override": options.get("source_override"), "source_obs_columns": original_fields, "source_var_columns": original_var_columns,
                  "stable_gene_ID_source": stable, "gene_axis_sha256": ref_axis, "qc_policy": "preserve_bound_absence",
                  "doublet_status": "unknown_absent", "sample_boundary_status": "unverified_no_sample_field_in_census_schema",
                  "count_depth_semantics": depth_record}
    adapter.save_json(output / "normalization_provenance.json", provenance)
    adapter.save_json(output / "count_depth_validation.json", depth_record)
    adapter.save_json(output / "qc_evidence_status.json", {"status": "unknown_absent_source_flags", "unknown_cells": raw.n_obs,
        "cells_filtered": 0, "metacell_purity_status": "not_computed_preparation_only", "formal_purity_gate_evaluable": False,
        "formal_purity_gate_passed": None, "eligible_for_oca": False})
    record = {"status": "input_prepared", "donor": group, "n_cells": raw.n_obs, "n_genes": raw.n_vars, "nnz": int(raw.X.nnz),
              "total_counts": int(counts.sum()), "source_binding": binding, "sources": source_records,
              "all_selected_rows_integer_nonnegative_finite": True,
              "all_row_totals_match_metadata": depth_record["rows_without_numeric_raw_sum"] == 0,
              "complete_selected_groups_verified": True, "qc_vector_bound_to_source_metadata": None,
              "retained_predicted_doublet_true": None, "unknown_doublet_status_cells": raw.n_obs,
              "primary_identity": {k: v for k, v in selected.items() if k not in ("members", "files")},
              "runtime": state, "input_adapter_sha256": adapter.sha(__file__),
              "raw_input_sha256": adapter.sha(output / "full_gene_raw_input.h5ad"),
              "normalization_provenance_sha256": adapter.sha(output / "normalization_provenance.json"),
              "construction_authorized": manifest.get("construction_authorized", False), "eligible_for_oca": False,
              "obs_count_reader": reader if reader == "reference" else fast.READER_VERSION}
    adapter.save_json(output / "input_manifest.json", record)
    print(json.dumps({k: record[k] for k in ("status", "donor", "n_cells", "n_genes", "total_counts")}), flush=True)
