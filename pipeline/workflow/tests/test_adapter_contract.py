"""Small synthetic/static contracts; Slurm only; never constructs or evaluates.

Run against the historical adapter first (expected missing-feature failures),
then apply the reviewed patch and run the affected cases, then this suite once.
All invented identifiers below belong exclusively to synthetic test fixtures.
"""
import argparse
import ast
import copy
import importlib.util
import json
import os
import platform
from pathlib import Path
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
EX = HERE.parent
PILOT = EX / "pilot_mc2"
assert os.environ.get("SLURM_JOB_ID"), "Slurm allocation required"
assert os.environ.get("SLURM_NTASKS") == "1"
assert 1 <= int(os.environ["SLURM_CPUS_PER_TASK"]) <= 2

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

spec = importlib.util.spec_from_file_location("mc2_adapter_contract", PILOT / "run_mc2_pilot.py")
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)
BASE = json.loads((HERE / "snapshots/mc2_umi80000_config.json").read_text())
assert adapter.importlib.metadata.version("metacells") == BASE["package_version"]
assert adapter.mc.ut.get_processors_count() == int(os.environ["SLURM_CPUS_PER_TASK"])
phase = os.environ["AGENT2_CONTRACT_PHASE"]
runtime_path = HERE / "validation" / (phase + "_runtime.json")
assert not runtime_path.exists(), "Do not overwrite a recorded test invocation"
adapter.save_json(runtime_path, {
    "hostname": platform.node(), "slurm_job_id": os.environ["SLURM_JOB_ID"],
    "slurm_step_id": os.environ.get("SLURM_STEP_ID"), "ntasks": 1,
    "cpus_per_task": int(os.environ["SLURM_CPUS_PER_TASK"]), "phase": phase,
    "versions": {p: adapter.importlib.metadata.version(p) for p in ["metacells", "anndata", "numpy", "pandas", "scipy", "h5py"]},
    "official_source": adapter.official_state(BASE), "adapter_sha256": adapter.sha(PILOT / "run_mc2_pilot.py"),
    "test_sha256": adapter.sha(Path(__file__)), "new_real_expression_read": False,
    "construct_or_detect_called": False, "eligible_for_oca": False})
print(f"Verified runtime: node={platform.node()} job={os.environ['SLURM_JOB_ID']} phase={phase}", flush=True)


def new_config():
    config = copy.deepcopy(BASE)
    config["study"] = "SYNTHETIC_NEW_STUDY"
    config["boundaries"] = {"dataset_id": config["study"], "region": "fixture_region"}
    config["donors"] = {"fixture_group": {"donor_ID": "001", "sample_ID": "0007", "disease": "fixture_only"}}
    return config


class AdapterContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="contract_", dir=HERE / "tmp")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        old = adapter.CONFIG_PATH
        self.addCleanup(setattr, adapter, "CONFIG_PATH", old)
        adapter.CONFIG_PATH = self.root / "config.json"
        adapter.save_json(adapter.CONFIG_PATH, BASE)

    def api(self, name):
        self.assertTrue(hasattr(adapter, name), f"Missing proposed adapter API: {name}")
        return getattr(adapter, name)

    def prepared(self):
        prepared = self.root / "prepared"
        prepared.mkdir()
        adapter.save_json(prepared / "config_snapshot.json", BASE)
        adapter.save_json(prepared / "input_manifest.json", {
            "runtime": {"config_path": str(adapter.CONFIG_PATH), "config_sha256": adapter.sha(adapter.CONFIG_PATH)}})
        return prepared

    def fixture(self):
        config = new_config()
        obs = pd.DataFrame({"donor_ID": ["001", "001"], "sample_ID": ["0007", "0007"],
                            "dataset_id": [config["study"]] * 2, "region": ["fixture_region"] * 2,
                            "disease": ["fixture_only"] * 2}, index=["00001", "00002"])
        var = pd.DataFrame({"ens": ["fixture_gene_1", "fixture_gene_2"]}, index=["fixture_symbol_1", "fixture_symbol_2"])
        raw = ad.AnnData(X=sparse.csr_matrix([[1, 2], [3, 4]]), obs=obs, var=var)
        clean = raw.copy()
        native = ad.AnnData(X=sparse.csr_matrix([[4, 6]]), obs=pd.DataFrame(index=["fixture_mc"]), var=var.copy())
        return config, raw, clean, native

    def test_legacy_roots_and_namespace_remain_exact(self):
        roots = self.api("resolve_data_roots")(BASE, None, None)
        self.assertEqual(roots, (PILOT / "inputs", PILOT / "runs"))
        self.assertEqual(self.api("metacell_namespace")(BASE, "AD1"), "GSE157827::GSM4775561")

    def test_cli_roots_without_running_workflow(self):
        tree = ast.parse((PILOT / "run_mc2_pilot.py").read_text())
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        nodes = []
        for node in main.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "parser" for t in node.targets):
                nodes.append(node)
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == "parser.add_argument":
                nodes.append(node)
        namespace = {"argparse": argparse, "Path": Path, "ROOT": PILOT}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "<parser-only>", "exec"), namespace)
        parser = namespace["parser"]
        self.assertIn("--input-root", parser.format_help())
        self.assertIn("--output-root", parser.format_help())
        default = parser.parse_args(["construct", "AD1"])
        self.assertEqual(default.config, PILOT / "config.json")
        self.assertEqual(default.attempt, "attempt01")
        explicit = parser.parse_args(["construct", "fixture_group", "--input-root", str(self.root / "inputs"),
                                      "--output-root", str(self.root / "runs")])
        self.assertEqual(explicit.input_root, self.root / "inputs")
        self.assertEqual(explicit.output_root, self.root / "runs")

    def test_new_study_requires_explicit_separate_roots(self):
        resolve = self.api("resolve_data_roots")
        for left, right in [(None, None), (self.root / "inputs", None), (None, self.root / "runs"),
                            (PILOT / "inputs/new", self.root / "runs"),
                            (self.root / "inputs", PILOT / "runs/new")]:
            with self.subTest(left=left, right=right), self.assertRaises((ValueError, AssertionError)):
                resolve(new_config(), left, right)
        self.assertEqual(resolve(new_config(), self.root / "inputs", self.root / "runs"),
                         (self.root / "inputs", self.root / "runs"))

    def test_namespace_preserves_numeric_ids_and_separates_groups(self):
        namespace = self.api("metacell_namespace")
        config = new_config()
        value = namespace(config, "fixture_group")
        self.assertEqual(value, "SYNTHETIC_NEW_STUDY::001::0007::fixture_group")
        config["donors"]["fixture_group_2"] = copy.deepcopy(config["donors"]["fixture_group"])
        self.assertNotEqual(value, namespace(config, "fixture_group_2"))
        self.assertNotIn("GSE157827", value)

    def test_new_study_cannot_use_legacy_identity_reader(self):
        # This must reject before opening the legacy GEO file, even with a valid historical sample.
        config = copy.deepcopy(BASE)
        config["study"] = "SYNTHETIC_NEW_STUDY"
        with self.assertRaisesRegex((AssertionError, ValueError), "source.*handoff|legacy.*study"):
            adapter.source_identity(config, "AD1")

    def test_prepared_config_hash_change_rejected(self):
        prepared = self.prepared()
        adapter.validate_prepared_config(BASE, prepared)
        adapter.CONFIG_PATH.write_text(adapter.CONFIG_PATH.read_text() + "\n")
        with self.assertRaisesRegex(AssertionError, "source changed"):
            adapter.validate_prepared_config(BASE, prepared)

    def test_prepared_snapshot_and_input_contract_change_rejected(self):
        prepared = self.prepared()
        bad = copy.deepcopy(BASE)
        bad["counts_input"] = "X"
        with self.assertRaisesRegex(AssertionError, "contract differs"):
            adapter.validate_prepared_config(bad, prepared)
        adapter.save_json(prepared / "config_snapshot.json", bad)
        with self.assertRaisesRegex(AssertionError, "snapshot differs"):
            adapter.validate_prepared_config(BASE, prepared)

    def test_source_ready_and_manifest_hash_binding(self):
        bind = self.api("validate_source_binding")
        manifest = self.root / "selection_manifest.json"
        adapter.save_json(manifest, {"synthetic_fixture_only": True})
        ready = self.root / "READY.json"
        adapter.save_json(ready, {"status": "ready_for_preparation", "blocking_issues": [], "limitations": [],
                                 "selection_manifest_path": str(manifest), "selection_manifest_sha256": adapter.sha(manifest)})
        binding = {"ready_path": str(ready), "ready_sha256": adapter.sha(ready),
                   "selection_manifest_path": str(manifest), "selection_manifest_sha256": adapter.sha(manifest)}
        bind(binding)
        manifest.write_text(manifest.read_text() + "\n")
        with self.assertRaises((AssertionError, ValueError)):
            bind(binding)
        binding["selection_manifest_sha256"] = adapter.sha(manifest)
        with self.assertRaises((AssertionError, ValueError)):
            bind(binding)  # READY must still agree; changing only our record is insufficient.
        ready.write_text(ready.read_text() + "\n")
        with self.assertRaises((AssertionError, ValueError)):
            bind(binding)

    def test_blocked_source_is_rejected_even_with_valid_hashes(self):
        bind = self.api("validate_source_binding")
        manifest = self.root / "selection_manifest.json"
        adapter.save_json(manifest, {})
        for status, issues in [("blocked", []), ("ready_for_preparation", ["identity conflict"])]:
            ready = self.root / "READY.json"
            adapter.save_json(ready, {"status": status, "blocking_issues": issues,
                                     "selection_manifest_path": str(manifest), "selection_manifest_sha256": adapter.sha(manifest)})
            binding = {"ready_path": str(ready), "ready_sha256": adapter.sha(ready),
                       "selection_manifest_path": str(manifest), "selection_manifest_sha256": adapter.sha(manifest)}
            with self.subTest(status=status, issues=issues), self.assertRaises((AssertionError, ValueError)):
                bind(binding)

    def test_missing_and_numeric_metadata_read_without_coercion(self):
        path = self.root / "metadata_fixture.h5"
        with h5py.File(path, "w") as handle:
            column = handle.create_group("column")
            column.create_dataset("categories", data=np.array(["001", "NA", ""], dtype=h5py.string_dtype()))
            column.create_dataset("codes", data=[0, -1, 1, 2])
        with h5py.File(path, "r") as handle:
            self.assertEqual(adapter.read_column(handle["column"]), ["001", None, "NA", ""])

    def test_cross_donor_sample_study_boundary_rejected(self):
        validate = self.api("validate_group_metadata")
        config, raw, _, _ = self.fixture()
        validate(config, "fixture_group", raw.obs)
        for field, value in [("donor_ID", "1"), ("sample_ID", "7"), ("dataset_id", "GSE157827"),
                             ("region", "elsewhere"), ("disease", "unknown")]:
            bad = raw.obs.copy()
            bad.loc[bad.index[1], field] = value
            with self.subTest(field=field), self.assertRaises((AssertionError, ValueError)):
                validate(config, "fixture_group", bad)

    def test_missing_boundary_is_not_fabricated(self):
        validate = self.api("validate_group_metadata")
        config, raw, _, _ = self.fixture()
        for value in [None, "", "unknown"]:
            bad = raw.obs.copy()
            bad.loc[bad.index[0], "donor_ID"] = value
            with self.subTest(value=value), self.assertRaises((AssertionError, ValueError)):
                validate(config, "fixture_group", bad)

    def test_gene_axis_and_member_order_mismatch_rejected(self):
        validate = self.api("validate_export_axes")
        _, raw, clean, native = self.fixture()
        validate(raw, clean, native)
        bad = native[:, ::-1].copy()
        with self.assertRaises((AssertionError, ValueError)):
            validate(raw, clean, bad)
        bad = clean[::-1, :].copy()
        with self.assertRaises((AssertionError, ValueError)):
            validate(raw, bad, native)
        bad = clean.copy()
        bad.var_names = ["missing_fixture_gene", clean.var_names[1]]
        with self.assertRaises((AssertionError, ValueError)):
            validate(raw, bad, native)
        bad = clean.copy()
        bad.var.loc[bad.var_names[0], "ens"] = "different_fixture_gene"
        with self.assertRaises((AssertionError, ValueError)):
            validate(raw, bad, native)

    def test_equal_gene_ids_accept_pruned_categorical_storage(self):
        _, raw, _, _ = self.fixture()
        raw.var["ens"] = pd.Categorical(raw.var["ens"])
        clean = raw[:, :1].copy()
        clean.var["ens"] = clean.var["ens"].cat.remove_unused_categories()
        native = ad.AnnData(X=sparse.csr_matrix([[4]]),
                            obs=pd.DataFrame(index=["fixture_mc"]), var=clean.var.copy())
        self.assertEqual(raw.var.iloc[:1]["ens"].tolist(), clean.var["ens"].tolist())
        self.api("validate_export_axes")(raw, clean, native)

    def checkpoint_fixture(self, legacy):
        config = copy.deepcopy(BASE) if legacy else new_config()
        group = "AD1" if legacy else "fixture_group"
        donor = config["donors"][group].get("donor_ID", group)
        sample = config["donors"][group]["sample_ID"]
        input_root, run_root = self.root / "inputs", self.root / "runs"
        for name, value in [("INPUT_ROOT", input_root), ("OUTPUT_ROOT", run_root)]:
            self.addCleanup(setattr, adapter, name, getattr(adapter, name))
            setattr(adapter, name, value)
        prepared, run = input_root / group, run_root / group / "fixture_attempt"
        prepared.mkdir(parents=True)
        run.mkdir(parents=True)
        adapter.save_json(adapter.CONFIG_PATH, config)
        adapter.save_json(prepared / "config_snapshot.json", config)
        adapter.save_json(run / "config_snapshot.json", config)
        adapter.save_json(run / "effective_arguments.json", {"synthetic_checkpoint_fixture": True})
        ids = [f"{i:05d}" for i in range(6)]
        obs = pd.DataFrame(index=ids)
        for field, value in {**config["boundaries"], "donor_ID": donor, "sample_ID": sample,
                             "disease": config["donors"][group]["disease"]}.items():
            obs[field] = value
        obs["cell_type"] = ["Astrocyte"] * 4 + ["Neuron", "NA"]
        obs["predicted_doublet"] = False
        obs["audit_source_file"] = str(self.root / "synthetic_source.h5ad")
        obs["audit_source_row"] = np.arange(6)
        obs["audit_global_cell_id"] = [f"{adapter.metacell_namespace(config, group)}::{i}" for i in ids]
        var = pd.DataFrame({"ens": ["fixture_ens_1", "fixture_ens_mt", "fixture_ens_zero"]},
                           index=["fixture_symbol_1", "MT-fixture", "ZERO-fixture"])
        raw = ad.AnnData(X=sparse.csr_matrix([[i + 1, 2, 0] for i in range(6)], dtype=np.int64), obs=obs, var=var)
        raw.write_h5ad(prepared / "full_gene_raw_input.h5ad")
        raw.obs.to_csv(prepared / "cell_metadata.tsv", sep="\t", index_label="source_cell_id")
        assignments = ad.AnnData(obs=raw.obs.copy(), var=raw.var.iloc[:1].copy())
        assignments.obs["metacell"] = [0, 0, 0, 0, 0, -1]
        assignments.write_h5ad(run / "official_cell_assignments.h5ad")
        native = ad.AnnData(X=sparse.csr_matrix([[1.0]]), var=assignments.var.copy(),
                            obs=pd.DataFrame({"grouped": [5], "total_umis": [15]}, index=["fixture0"]))
        native.layers["total_umis"] = sparse.csr_matrix([[15]])
        native.write_h5ad(run / "official_native_metacells.h5ad")
        manifest = {"runtime": {"config_path": str(adapter.CONFIG_PATH), "config_sha256": adapter.sha(adapter.CONFIG_PATH)},
                    "raw_input_sha256": adapter.sha(prepared / "full_gene_raw_input.h5ad")}
        if not legacy:
            selection = self.root / "selection_manifest.json"
            ready = self.root / "READY.json"
            adapter.save_json(selection, {"synthetic_checkpoint_fixture": True})
            adapter.save_json(ready, {"status": "ready_for_preparation", "blocking_issues": [],
                                     "selection_manifest_path": str(selection), "selection_manifest_sha256": adapter.sha(selection)})
            manifest["source_binding"] = {"ready_path": str(ready), "ready_sha256": adapter.sha(ready),
                                          "selection_manifest_path": str(selection), "selection_manifest_sha256": adapter.sha(selection)}
        adapter.save_json(prepared / "input_manifest.json", manifest)
        checkpoint = {"phase": "official_completed", "donor": group, "attempt": "fixture_attempt",
                      "config_sha256": adapter.sha(adapter.CONFIG_PATH), "raw_input_path": str(prepared / "full_gene_raw_input.h5ad"),
                      "raw_input_sha256": manifest["raw_input_sha256"],
                      "official_cell_assignments_sha256": adapter.sha(run / "official_cell_assignments.h5ad"),
                      "official_native_sha256": adapter.sha(run / "official_native_metacells.h5ad"),
                      "native_phase_elapsed_seconds": 0, "max_rss_kib_self": 0}
        adapter.save_json(run / "checkpoint_manifest.json", checkpoint)
        return config, group, run

    def test_checkpoint_export_new_study_and_legacy_without_construction(self):
        # Construct nothing: checkpoints are tiny explicit fixtures, never biological results.
        for legacy in [False, True]:
            with self.subTest(legacy=legacy):
                config, group, run = self.checkpoint_fixture(legacy)
                adapter.resume_export(config, group, "fixture_attempt", run, "project_exports")
                project = run / "project_exports"
                result = ad.read_h5ad(project / "full_gene_raw_sums.h5ad")
                np.testing.assert_array_equal(result.X.toarray(), [[15, 10, 0]])
                self.assertEqual(result.n_vars, 3)
                self.assertEqual(result.obs.reference_purity_all_members.tolist(), [0.8])
                self.assertTrue(result.obs.reference_purity_ge_0_80.all())
                members = pd.read_csv(project / "membership_and_cell_metadata.tsv", sep="\t", dtype=str, keep_default_na=False)
                self.assertEqual(members.source_cell_id.tolist(), [f"{i:05d}" for i in range(6)])
                self.assertEqual(members.global_metacell_id.iloc[-1], "")
                self.assertEqual(members.native_metacell_index.iloc[-1], "-1")
                if not legacy:
                    self.assertEqual(set(members.donor_ID), {"001"})
                    self.assertEqual(set(members.sample_ID), {"0007"})
                    self.assertNotIn("GSE157827", result.obs_names[0])
                else:
                    self.assertTrue(result.obs_names[0].startswith("GSE157827::GSM4775561::MC2::"))
                validation = json.loads((project / "organized_metadata/validation.json").read_text())
                self.assertTrue(validation["all_original_metadata_roundtrip_exact"])
                # Each subcase uses distinct groups under the same synthetic input/run roots.

    def test_checkpoint_hash_change_rejected_before_export(self):
        config, group, run = self.checkpoint_fixture(False)
        checkpoint = json.loads((run / "checkpoint_manifest.json").read_text())
        checkpoint["official_native_sha256"] = "0" * 64
        adapter.save_json(run / "checkpoint_manifest.json", checkpoint)
        with self.assertRaises(AssertionError):
            adapter.resume_export(config, group, "fixture_attempt", run, "rejected_export")
        self.assertFalse((run / "rejected_export").exists())

    def test_original_counts_contract_rejects_invalid_values(self):
        for value in [-1, 0.5, np.nan, np.inf]:
            with self.subTest(value=value), self.assertRaises(AssertionError):
                adapter.check_counts(sparse.csr_matrix([[value, 1]]))

    def test_scientific_calls_and_fixed_files_unchanged(self):
        before = ast.parse((HERE / "snapshots/run_mc2_pilot.before.py").read_text())
        after = ast.parse((PILOT / "run_mc2_pilot.py").read_text())
        def calls(tree):
            result = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    name = ast.unparse(node.func)
                    if name.startswith("mc.pl."):
                        node = copy.deepcopy(node)
                        if name == "mc.pl.extract_clean_data":
                            node.keywords = [k for k in node.keywords if k.arg != "name"]
                        result.append(ast.dump(node, include_attributes=False))
            return sorted(result)
        self.assertEqual(calls(before), calls(after))
        for current, saved in [(PILOT / "variants/umi80000_seed42/config.json", "mc2_umi80000_config.json"),
                               (EX / "metadata_export.py", "metadata_export.before.py"),
                               (EX / "pilot_mcrigor/config.json", "mcrigor_config.json"),
                               (EX / "pilot_mcrigor/official_detect_call.R", "official_detect_call.before.R")]:
            self.assertEqual(adapter.sha(current), adapter.sha(HERE / "snapshots" / saved))
        self.assertEqual(BASE["construction_kwargs"], {
            "target_metacell_size": 48, "target_metacell_umis": 80000, "min_metacell_size": 12,
            "must_complete_cover": False, "quick_and_dirty": False, "random_seed": 42})


if __name__ == "__main__":
    unittest.main(verbosity=2)
