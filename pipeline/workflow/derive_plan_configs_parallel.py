"""Derive frozen per-group MC2 configs concurrently without changing policy.

The scientific transformation remains mc2_depth_policy.derive. This module only
schedules independent prepared groups and assembles the same group-plan shape
consumed by run_group_stage.py.
"""
import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def derive_one(task):
    # Import after the worker-specific thread budget is installed.
    os.environ.update(task["thread_env"])
    from mc2_depth_policy import derive
    evidence = derive(
        Path(task["config"]), Path(task["prepared"]), Path(task["output_config"]), Path(task["evidence"]),
        task["min_genes"], task["mode"], task["target_cells"], task["downsample_quantile"], task["guard"],
        task["split_factor"], task["feature_guard"], task["require_feature_deficit"], task["min_pile_size"],
    )
    return task["group_id"], evidence


def main(args):
    assert os.environ.get("SLURM_JOB_ID") and os.environ.get("SLURM_NTASKS") == "1"
    cpus = int(os.environ["SLURM_CPUS_PER_TASK"])
    assert 1 <= args.workers <= cpus
    output_root = args.output_root.resolve()
    assert not output_root.exists(), "Never overwrite a frozen derivation batch"
    output_root.mkdir(parents=True)
    selection = json.loads(args.selection_json.read_text())
    source_plans = json.loads(args.source_plans.read_text())
    assert set(selection) == set(source_plans)
    inner = max(1, cpus // args.workers)
    thread_env = {key: str(inner) for key in (
        "METACELLS_PROCESSORS_COUNT", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS")}
    tasks = []
    plan_sources = {}
    for batch_name, requested in selection.items():
        old_plan_path = Path(source_plans[batch_name]).resolve()
        old = json.loads(old_plan_path.read_text())
        by_id = {group["group_id"]: group for group in old["groups"]}
        assert len(by_id) == len(old["groups"]) and set(requested).issubset(by_id)
        batch_root = output_root / batch_name
        for folder in ("configs", "group_specs", "policy_evidence"):
            (batch_root / folder).mkdir(parents=True)
        plan_sources[batch_name] = {"old": old, "old_plan": str(old_plan_path), "batch_root": batch_root,
                                    "requested": requested, "by_id": by_id}
        for group_id in requested:
            group = by_id[group_id]
            tasks.append({"group_id": group_id, "batch_name": batch_name, "config": group["config"],
                          "prepared": group["prepared_input_dir"], "output_config": str(batch_root / "configs" / f"{group_id}.json"),
                          "evidence": str(batch_root / "policy_evidence" / f"{group_id}.json"), "thread_env": thread_env,
                          "min_genes": args.min_genes, "mode": args.mode, "target_cells": args.target_cells,
                          "downsample_quantile": args.downsample_quantile, "guard": args.guard,
                          "split_factor": args.split_factor, "feature_guard": args.feature_guard,
                          "require_feature_deficit": args.require_feature_deficit, "min_pile_size": args.min_pile_size})
    assert tasks and len({task["group_id"] for task in tasks}) == len(tasks)
    status_path = output_root / "DERIVATION_STATUS.json"
    save(status_path, {"status": "running", "groups": len(tasks), "workers": args.workers, "inner_threads": inner,
                       "job": os.environ["SLURM_JOB_ID"], "scientific_policy_module": str(Path(__file__).with_name("mc2_depth_policy.py"))})
    evidence_by_id = {}
    group_failures = {}
    try:
        context = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
            futures = {pool.submit(derive_one, task): task["group_id"] for task in tasks}
            for future in concurrent.futures.as_completed(futures):
                try:
                    group_id, evidence = future.result()
                except Exception as error:  # opt-in only (2026-11-10): one group's failure must not stop the others
                    if not args.skip_failed_groups:
                        raise
                    group_failures[futures[future]] = repr(error)
                    print(json.dumps({"group_id": futures[future], "status": "derive_failed", "error": repr(error)}), flush=True)
                    continue
                evidence_by_id[group_id] = evidence
                print(json.dumps({"group_id": group_id, "status": "derived"}), flush=True)
        assert evidence_by_id, "no group derived"
        for source in plan_sources.values():  # failed groups are left out of the new plan (status: not_derived)
            source["requested"] = [g for g in source["requested"] if g in evidence_by_id]
        index = []
        for batch_name, source in plan_sources.items():
            new_groups = []
            new_root = source["batch_root"]
            for group_id in source["requested"]:
                old_group = source["by_id"][group_id]
                config = new_root / "configs" / f"{group_id}.json"
                evidence_path = new_root / "policy_evidence" / f"{group_id}.json"
                spec = json.loads(Path(old_group["group_spec"]).read_text())
                spec.update(mc2_run_dir=str(new_root / "runs" / group_id / "attempt01"),
                            project_export_dir=str(new_root / "runs" / group_id / "attempt01/project_exports"))
                spec_path = new_root / "group_specs" / f"{group_id}.json"
                save(spec_path, spec)
                new_group = {**old_group, **spec, "config": str(config), "config_sha256": sha(config),
                             "group_spec": str(spec_path), "run_root": str(new_root / "runs"),
                             "mcrigor_root": str(new_root / "unused_single_candidate")}
                new_groups.append(new_group)
                evidence = evidence_by_id[group_id]
                index.append({"group_id": group_id, "study_id": old_group["study_id"], "source_batch": batch_name,
                              "old_group": old_group, "new_group": new_group, "plan": str(new_root / "group_plan.json"),
                              "policy_evidence": str(evidence_path), "target_UMIs": evidence["new_target_UMIs"],
                              "same_scientific_configuration": evidence["same_scientific_configuration"]})
            plan = {"source_binding": source["old"]["source_binding"], "batch_root": str(new_root), "groups": new_groups,
                    "status": "authorized_experimental_policy", "eligible_for_oca": False,
                    "parallel_config_derivation": {"workers": args.workers, "scientific_policy_unchanged": True}}
            save(new_root / "group_plan.json", plan)
        save(args.index_output, index)
        save(status_path, {"status": "completed" if not group_failures else "completed_with_group_failures",
                           "groups": len(tasks), "derived": len(evidence_by_id), "derive_failed": group_failures,
                           "workers": args.workers, "inner_threads": inner,
                           "job": os.environ["SLURM_JOB_ID"], "index": str(args.index_output.resolve()),
                           "policy_sha256": sha(Path(__file__).with_name("mc2_depth_policy.py")),
                           "orchestrator_sha256": sha(__file__)})
    except BaseException as error:
        save(status_path, {"status": "failed", "groups": len(tasks), "workers": args.workers,
                           "job": os.environ["SLURM_JOB_ID"], "error": repr(error)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-json", type=Path, required=True)
    parser.add_argument("--source-plans", type=Path, required=True, help="JSON object: batch name -> existing group_plan.json")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--index-output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--min-genes", type=int)
    parser.add_argument("--mode", choices=("mean", "compatible"), default="mean")
    parser.add_argument("--target-cells", type=int)
    parser.add_argument("--downsample-quantile", type=float)
    parser.add_argument("--guard", action="store_true")
    parser.add_argument("--split-factor", type=float)
    parser.add_argument("--feature-guard", action="store_true")
    parser.add_argument("--require-feature-deficit", action="store_true")
    parser.add_argument("--min-pile-size", type=int)
    parser.add_argument("--skip-failed-groups", action="store_true",
                        help="record a group whose derivation raises and continue with the others (default: abort)")
    main(parser.parse_args())
