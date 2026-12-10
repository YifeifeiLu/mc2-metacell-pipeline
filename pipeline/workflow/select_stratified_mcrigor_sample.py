"""Freeze deterministic study-level mcRigor samples from completed MC2 plans."""
import argparse
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def evenly_spaced(rows, count):
    if count == 0:
        return []
    if count == len(rows):
        return rows
    positions = [min(len(rows) - 1, math.floor((index + 0.5) * len(rows) / count)) for index in range(count)]
    assert len(set(positions)) == count
    return [rows[position] for position in positions]


def select(plan_path, fraction, minimum, maximum):
    plan_path = Path(plan_path).resolve()
    plan = json.loads(plan_path.read_text())
    groups = []
    for group in plan["groups"]:
        result = Path(group["mc2_run_dir"]) / "result_summary.json"
        assert result.exists(), f"Study not construction-complete: {group['group_id']}"
        config = json.loads(Path(group["config"]).read_text())
        donor = config["donors"][group["group_id"]]
        groups.append({"group": group, "group_id": group["group_id"], "study_id": group["study_id"],
                       "condition": donor["disease"], "assay": str(config.get("boundaries", {}).get("assay", "unknown")),
                       "n_cells": int(donor["expected_cells"]), "result_summary": str(result),
                       "result_summary_sha256": sha(result)})
    assert groups and len({row["study_id"] for row in groups}) == 1
    n = len(groups)
    target = n if n < minimum else min(maximum, max(minimum, math.ceil(n * fraction)))
    ranked = sorted(groups, key=lambda row: (row["n_cells"], row["group_id"]))
    for rank, row in enumerate(ranked):
        row["size_bin"] = min(2, math.floor(rank * 3 / n))
    strata = defaultdict(list)
    for row in groups:
        strata[(row["condition"], row["assay"], row["size_bin"])].append(row)
    quotas = {}
    fractional = []
    assigned = 0
    for key, rows in strata.items():
        raw = target * len(rows) / n
        quota = math.floor(raw)
        quotas[key] = quota
        assigned += quota
        fractional.append((raw - quota, len(rows), key))
    for _, _, key in sorted(fractional, key=lambda item: (-item[0], -item[1], item[2]))[:target - assigned]:
        quotas[key] += 1
    chosen = []
    for key in sorted(strata):
        rows = sorted(strata[key], key=lambda row: (row["n_cells"], row["group_id"]))
        chosen.extend(evenly_spaced(rows, quotas[key]))
    assert len(chosen) == target and len({row["group_id"] for row in chosen}) == target
    selected_ids = {row["group_id"] for row in chosen}
    sampled_plan = {**plan, "groups": [group for group in plan["groups"] if group["group_id"] in selected_ids],
                    "status": "frozen_stratified_mcrigor_sample",
                    "sampling": {"fraction": fraction, "minimum": minimum, "maximum": maximum,
                                 "strata": ["condition", "assay", "within-study input-size tertile"],
                                 "uses_quality_results": False}}
    return {"plan_path": str(plan_path), "plan_sha256": sha(plan_path), "study_id": groups[0]["study_id"],
            "n_groups": n, "n_selected": target,
            "selected": [{k: row[k] for k in ("group_id", "condition", "assay", "size_bin", "n_cells",
                                                          "result_summary", "result_summary_sha256")} for row in chosen],
            "sampled_plan": sampled_plan}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fraction", type=float, default=0.10)
    parser.add_argument("--min-per-study", type=int, default=8)
    parser.add_argument("--max-per-study", type=int, default=24)
    args = parser.parse_args()
    assert os.environ.get("SLURM_JOB_ID"), "Run plan validation in a Slurm allocation"
    assert 0 < args.fraction <= 1 and 1 <= args.min_per_study <= args.max_per_study
    output = args.output.resolve()
    records = []
    for plan_path in args.plan:
        record = select(plan_path, args.fraction, args.min_per_study, args.max_per_study)
        sampled_path = output.parent / "plans" / (Path(plan_path).parent.name + "__sampled.json")
        save(sampled_path, record.pop("sampled_plan"))
        record["sampled_plan"] = str(sampled_path)
        record["sampled_plan_sha256"] = sha(sampled_path)
        records.append(record)
    save(output, {"status": "frozen", "rules": {"fraction": args.fraction, "min_per_study": args.min_per_study, "max_per_study": args.max_per_study,
                                                   "strata": ["condition", "assay", "input-size tertile"],
                                                   "quality_blind": True},
                  "studies": records, "selected_total": sum(row["n_selected"] for row in records),
                  "job": os.environ["SLURM_JOB_ID"], "script_sha256": sha(__file__)})
    print(json.dumps({"studies": len(records), "selected_total": sum(row["n_selected"] for row in records)}))
