"""Synthetic IO only. Never calls MC2, DETECT, normalization or feature selection."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import unittest

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse, io

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT.parent
assert os.environ.get("SLURM_NTASKS") == "1" and 1 <= int(os.environ["SLURM_CPUS_PER_TASK"]) <= 2


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(p, obj):
    p.write_text(json.dumps(obj, indent=2) + "\n")


def fixture(root, study="SYNTHETIC_STUDY"):
    root.mkdir(parents=True)
    prepared = root / "prepared"
    run = root / "run"
    project = run / "project_exports"
    prepared.mkdir(); project.mkdir(parents=True)
    group = "group001"
    cfg = json.loads((ROOT / "snapshots/mc2_umi80000_config.json").read_text())
    cfg.update(study=study, boundaries={"dataset_id": study}, donors={group: {
        "donor_ID": "001", "sample_ID": "0007", "disease": "fixture_only", "expected_cells": 6}})
    write(root / "config.json", cfg)
    write(prepared / "config_snapshot.json", cfg)
    obs = pd.DataFrame({"donor_ID": ["001"] * 6, "sample_ID": ["0007"] * 6,
        "dataset_id": [study] * 6, "disease": ["fixture_only"] * 6,
        "cell_type": pd.Categorical(["001", None, "NA", "", "Astrocyte", "neuron"]),
        "predicted_doublet": [False, True, False, False, False, False],
        "audit_global_cell_id": [f"{study}::{i:05d}" for i in range(6)]},
        index=["00001", "00002", "NA", "00004", "00005", "00006"])
    var = pd.DataFrame(index=["GeneA", "GeneB", "MT-Fixture", "GeneD"])
    counts = sparse.csr_matrix([[1, 2, 0, 0], [2, 1, 0, 0], [0, 0, 3, 1],
                               [0, 0, 4, 1], [0, 0, 5, 1], [1, 0, 1, 0]], dtype=np.int64)
    raw = ad.AnnData(counts, obs=obs, var=var)
    raw.write_h5ad(prepared / "full_gene_raw_input.h5ad")
    member = np.array([0, 0, 1, 1, 1, -1])
    assignments = ad.AnnData(obs=pd.DataFrame({"metacell": member}, index=obs.index), var=var.copy())
    assignments.write_h5ad(run / "official_cell_assignments.h5ad")
    names = [f"{study}::001::0007::MC{i}" for i in range(2)]
    mcobs = pd.DataFrame({"native_metacell_index": [0, 1], "n_cells": [2, 3],
                         "reference_purity_all_members": [0.5, 1/3]}, index=names)
    sums = sparse.vstack([sparse.csr_matrix(counts[:2].sum(axis=0)),
                          sparse.csr_matrix(counts[2:5].sum(axis=0))], format="csr")
    full = ad.AnnData(sums, obs=mcobs, var=var.copy())
    full.write_h5ad(project / "full_gene_raw_sums.h5ad")
    # This fixture's native object is an IO placeholder, not an MC2-generated result.
    full.write_h5ad(run / "official_native_metacells.h5ad")
    members = obs.copy()
    members["native_metacell_index"] = member
    members["global_metacell_id"] = [names[i] if i >= 0 else "" for i in member]
    members.to_csv(project / "membership_and_cell_metadata.tsv", sep="\t", index_label="source_cell_id")
    selected = {"group_id": group, "study_id": study, "donor_id": "001", "sample_id": "0007", "expected_n_cells": 6}
    write(root / "selection.json", {"status": "ready_for_preparation", "selected_groups": [selected], "blocking_issues": []})
    write(root / "READY.json", {"status": "ready_for_preparation", "blocking_issues": [],
        "selection_manifest_path": str(root / "selection.json"), "selection_manifest_sha256": sha(root / "selection.json")})
    binding = {"ready_path": str(root / "READY.json"), "ready_sha256": sha(root / "READY.json"),
        "selection_manifest_path": str(root / "selection.json"), "selection_manifest_sha256": sha(root / "selection.json")}
    write(prepared / "input_manifest.json", {"status": "input_prepared", "source_binding": binding,
        "raw_input_sha256": sha(prepared / "full_gene_raw_input.h5ad"), "total_counts": int(counts.sum()),
        "all_selected_rows_integer_nonnegative_finite": True,
        "runtime": {"config_path": str(root / "config.json"), "config_sha256": sha(root / "config.json")}})
    write(run / "checkpoint_manifest.json", {"phase": "official_completed", "donor": group,
        "config_sha256": sha(root / "config.json"), "raw_input_path": str(prepared / "full_gene_raw_input.h5ad"),
        "raw_input_sha256": sha(prepared / "full_gene_raw_input.h5ad"),
        "official_cell_assignments_sha256": sha(run / "official_cell_assignments.h5ad"),
        "official_native_sha256": sha(run / "official_native_metacells.h5ad")})
    spec = {**selected, "prepared_input_dir": str(prepared), "mc2_run_dir": str(run),
            "project_export_dir": str(project), "synthetic_fixture": True}
    write(root / "group.json", spec)
    return root / "group.json"


class InterfaceContracts(unittest.TestCase):
    def setUp(self):
        self.assertTrue((ROOT / "mcrigor_input.py").exists(), "Missing single-candidate input adapter")
        spec = importlib.util.spec_from_file_location("mcrigor_input", ROOT / "mcrigor_input.py")
        self.mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(self.mod)
        self.temp = tempfile.TemporaryDirectory(prefix="mcrigor_io_", dir=ROOT / "tmp")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.spec = fixture(self.root / "source")

    def prepare(self):
        return self.mod.prepare(self.spec, self.root / "outputs")

    def test_input_roundtrip_and_fixed_config(self):
        out = self.prepare()
        manifest = json.loads((out / "input_manifest.json").read_text())
        cells = (out / "cells.txt").read_text().splitlines()
        self.assertEqual(cells, ["00001", "00002", "NA", "00004", "00005", "00006"])
        self.assertEqual(io.mmread(out / "raw_counts_genes_by_cells.mtx").shape, (4, 6))
        members = pd.read_csv(out / "candidate_membership.tsv", sep="\t", dtype=str, keep_default_na=False)
        self.assertEqual(list(members), ["source_cell_id", "1"])
        self.assertEqual(members["1"].tolist(), ["C1M000000", "C1M000000", "C1M000001", "C1M000001", "C1M000001", ""])
        labels = pd.read_csv(out / "source_labels.tsv", sep="\t", dtype=str, keep_default_na=False)
        self.assertEqual(labels.cell_type.tolist(), ["001", "", "NA", "", "Astrocyte", "neuron"])
        self.assertEqual(labels.cell_type_is_missing.tolist(), ["False", "True", "False", "False", "False", "False"])
        cfg = json.loads((out / "config_snapshot.json").read_text())
        frozen = json.loads((EX / "pilot_mcrigor/config.json").read_text())
        self.assertEqual(cfg["detect_kwargs"], frozen["detect_kwargs"])
        self.assertEqual(cfg["seed"], 142)
        self.assertEqual(manifest["n_unassigned"], 1)
        self.assertFalse(manifest["eligible_for_oca"])

    def test_source_drift_rejected_and_recorded(self):
        with (self.root / "source/selection.json").open("a") as f: f.write(" ")
        with self.assertRaises(AssertionError): self.prepare()
        failure = json.loads(next((self.root / "outputs").rglob("failure_prepare.json")).read_text())
        self.assertEqual(failure["phase"], "prepare")

    def test_cross_donor_rejected(self):
        p = self.root / "source/prepared/full_gene_raw_input.h5ad"
        raw = ad.read_h5ad(p); raw.obs["donor_ID"] = ["different"] * 6; raw.write_h5ad(p)
        # Updating fixture hashes tests the identity guard, not just hash rejection.
        for name in ["prepared/input_manifest.json", "run/checkpoint_manifest.json"]:
            q = self.root / "source" / name; obj = json.loads(q.read_text()); obj["raw_input_sha256"] = sha(p); write(q, obj)
        with self.assertRaisesRegex(AssertionError, "Boundary mismatch donor_ID"): self.prepare()

    def test_gene_axis_rejected(self):
        p = self.root / "source/run/project_exports/full_gene_raw_sums.h5ad"
        full = ad.read_h5ad(p); full.var_names = full.var_names[::-1]; full.write_h5ad(p)
        with self.assertRaisesRegex(AssertionError, "gene axis"): self.prepare()

    def test_checkpoint_drift_rejected(self):
        with (self.root / "source/run/official_cell_assignments.h5ad").open("ab") as f: f.write(b"drift")
        with self.assertRaisesRegex(AssertionError, "checkpoint"): self.prepare()

    def test_full_count_aggregation_rejected(self):
        p = self.root / "source/run/project_exports/full_gene_raw_sums.h5ad"
        full = ad.read_h5ad(p); full.X.data[0] += 1; full.write_h5ad(p)
        with self.assertRaisesRegex(AssertionError, "raw sums"): self.prepare()

    def test_isolation_and_no_overwrite(self):
        first = self.prepare()
        second_spec = fixture(self.root / "second", "SYNTHETIC_OTHER_STUDY")
        second = self.mod.prepare(second_spec, self.root / "outputs")
        self.assertNotEqual(first, second)
        original = sha(first / "input_manifest.json")
        with self.assertRaises(FileExistsError): self.prepare()
        self.assertEqual(sha(first / "input_manifest.json"), original)

    def test_unsorted_saved_csr_keeps_counts_and_source_unchanged(self):
        p=self.root / "source/run/project_exports/full_gene_raw_sums.h5ad"
        full=ad.read_h5ad(p)
        for i in range(full.n_obs):
            left,right=full.X.indptr[i:i+2]
            full.X.indices[left:right]=full.X.indices[left:right][::-1]
            full.X.data[left:right]=full.X.data[left:right][::-1]
        full.X.has_sorted_indices=False
        full.write_h5ad(p)
        self.assertFalse(ad.read_h5ad(p).X.has_canonical_format)
        before=sha(p);out=self.prepare()
        self.assertEqual(sha(p),before)
        self.assertEqual(json.loads((out/"input_manifest.json").read_text())["total_counts"],23)

    def test_R_check_export_recovery_and_failures(self):
        out = self.prepare()
        result = subprocess.run([os.environ["AGENT2_RSCRIPT"], str(ROOT / "tests/test_mcrigor_interface.R"), str(out)],
                                text=True, capture_output=True)
        print(result.stdout, end="", flush=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        evidence = json.loads((out / "synthetic_R_checks.json").read_text())
        self.assertEqual(evidence["detect_calls"], 0)
        self.assertTrue(evidence["fixed_call_binding"] and evidence["export_recovery"] and evidence["failure_recorded"])
        saved = ROOT / "validation" / (os.environ["AGENT2_INTERFACE_PHASE"] + "_R_checks.json")
        self.assertFalse(saved.exists()); saved.write_text((out / "synthetic_R_checks.json").read_text())


if __name__ == "__main__":
    phase = os.environ["AGENT2_INTERFACE_PHASE"]
    runtime_path = ROOT / "validation" / (phase + "_runtime.json")
    assert not runtime_path.exists()
    write(runtime_path, {"hostname": platform.node(), "job": os.environ["SLURM_JOB_ID"],
        "step": os.environ.get("SLURM_STEP_ID"), "ntasks": 1, "cpus": int(os.environ["SLURM_CPUS_PER_TASK"]),
        "scope": "synthetic IO only", "real_expression_read": False, "detect_calls": 0,
        "files": {str(p): sha(p) for p in [Path(__file__), ROOT / "mcrigor_input.py", ROOT / "mcrigor_call.R"] if p.exists()}})
    unittest.main(verbosity=2)
