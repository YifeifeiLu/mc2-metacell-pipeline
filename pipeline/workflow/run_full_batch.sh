#!/usr/bin/env bash
# Full-library batch runner. Orchestration only: every stage goes through the existing shared
# entries (dispatch_plan_queue.sh -> run_group_stage.py; derive_plan_configs_parallel.py with the frozen
# policy). Each person runs only the batches assigned to them.
#
#   bash run_full_batch.sh BATCH_ROOT JOB_ID [PREP_CONC=20] [CONSTRUCT_CONC=14] [DERIVE_WORKERS=4] [DERIVE_MEM=120G]
#   Budget: PREP_CONC x (2 CPU, 24G) and CONSTRUCT_CONC x (4 CPU, 32G) must fit the allocation.
#
# Resumable: completed prepare/construct outputs are reused by run_group_stage.py; derivation only covers
# prepared groups not derived yet (new policy_vN root, never overwritten). Failed groups are NOT retried:
# they are listed in BATCH_STATUS.json for the maintainer. Never delete or move run directories.
set -euo pipefail
batch=$(realpath "$1"); job=$2; prep_conc=${3:-20}; cons_conc=${4:-14}; derive_workers=${5:-4}; derive_mem=${6:-120G}
EX=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
[[ -f "$batch/group_plan.json" ]] || { echo "no group_plan.json in $batch" >&2; exit 2; }
squeue --me -t RUNNING -h -o '%A' | grep -Fx "$job" >/dev/null || { echo "allocation $job not running for $(whoami)" >&2; exit 2; }
if [[ -n "${MC2_REQUIRED_ACCOUNT:-}" ]]; then acct=$(squeue -j "$job" -h -o '%a'); [[ "$acct" == "$MC2_REQUIRED_ACCOUNT" ]] || { echo "allocation account $acct is not $MC2_REQUIRED_ACCOUNT" >&2; exit 2; }; fi

umask 0002
export CENSUS_READER=fast                 # verified-equal fast readers (tests/test_census_fast_readers.py)
export MC2_RUNTIME=runtime_local.sh       # node-local numba/tmp caches (verified identical outputs)
repo=$(realpath -e "${METACELLS_REPO:-$EX/../../repositories/metacells}") || { echo "metacells repository not found" >&2; exit 2; }
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="$repo"   # read-only git status check across accounts
# preflight (before any group directory is created): the official-state check in run_mc2_pilot.py must work for this user
git -C "$repo" rev-parse HEAD >/dev/null && git -C "$repo" status --porcelain >/dev/null \
  || { echo "preflight: git cannot read $repo as $(whoami); stop and report to maintainer" >&2; exit 2; }
log="$batch/RUN_$(date -u +%Y%m%dT%H%M%SZ)_$(whoami)_${job}.log"
echo "{\"user\":\"$(whoami)\",\"job\":\"$job\",\"batch\":\"$batch\",\"prep_conc\":$prep_conc,\"construct_conc\":$cons_conc,\"started\":\"$(date -u +%FT%TZ)\"}" | tee -a "$log"

echo "== prepare $(date -u +%FT%TZ)" | tee -a "$log"
bash "$EX/dispatch_plan_queue.sh" "$batch/group_plan.json" prepare "$job" "$prep_conc" 2 "${PREP_MEM:-24G}" >> "$log" 2>&1 || true

echo "== derive $(date -u +%FT%TZ)" | tee -a "$log"
py() { srun --jobid="$job" --overlap --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=4G python3 - "$@"; }  # Python only inside Slurm
py "$batch" <<'PY' >> "$log"
import json, os, sys, glob
from pathlib import Path
b = Path(sys.argv[1]); p = json.loads((b / "group_plan.json").read_text())
derived = set()
for idx in glob.glob(str(b / "policy_v*/batch/group_plan.json")):
    derived |= {g["group_id"] for g in json.loads(Path(idx).read_text())["groups"]}
ready = [g["group_id"] for g in p["groups"] if (Path(g["prepared_input_dir"]) / "input_manifest.json").exists() and g["group_id"] not in derived]
n = 1
while (b / f"policy_v{n}").exists(): n += 1
(b / f"derive_v{n}_selection.json").write_text(json.dumps({"batch": ready}))
(b / "derive_source_plans.json").write_text(json.dumps({"batch": str(b / "group_plan.json")}))
print(json.dumps({"derive_round": n, "groups": len(ready)}))
(b / "NEXT_DERIVE_ROUND").write_text(str(n) if ready else "")
PY
round=$(cat "$batch/NEXT_DERIVE_ROUND")
if [[ -n "$round" ]]; then
  srun --jobid="$job" --overlap --nodes=1 --ntasks=1 --cpus-per-task=8 --mem="$derive_mem" bash -lc \
    'source "$1/runtime_local.sh"; exec "$AGENT2_PYTHON" "$1/derive_plan_configs_parallel.py" --selection-json "$2/derive_v$3_selection.json" --source-plans "$2/derive_source_plans.json" --output-root "$2/policy_v$3" --index-output "$2/policy_v$3.index.json" --workers "$4" --min-genes 2000 --mode mean --target-cells 24 --downsample-quantile 0.25 --guard --split-factor 1.25 --feature-guard --min-pile-size 2000' \
    _ "$EX" "$batch" "$round" "$derive_workers" >> "$log" 2>&1 || echo "derive round $round failed; see log (maintainer decides)" | tee -a "$log"
fi

echo "== construct $(date -u +%FT%TZ)" | tee -a "$log"
# Memory tier by group size (resource request only; same groups, config and code). Measured peak RSS is
# ~0.44 GB per 1k cells (time_estimate_v1/memory_fit.py), so 32G is not enough above ~70k cells.
# Groups >= LARGE_CELLS run in a parallel queue of 2 x 64G; the normal queue gives up 4 slots (same total budget).
large_cells=${LARGE_CELLS:-45000}
# CONSTRUCT_TIERS="min_cells:concurrency:memory,..." (e.g. giant batch "0:4:110G,250000:2:240G,600000:1:420G"):
# groups are split by expected_n_cells and the tiers run one after another, each at its own memory and
# concurrency, with CONS_CPUS (default 4, max 8) per group. Unset = the default two-tier behaviour below.
if [[ -n "${CONSTRUCT_TIERS:-}" ]]; then
  for plan in "$batch"/policy_v*/batch/group_plan.json; do
    [[ -f "$plan" ]] || continue
    py "$plan" "$CONSTRUCT_TIERS" <<'PY2' >> "$log"
import json, sys
from pathlib import Path
p = Path(sys.argv[1]); d = json.loads(p.read_text())
tiers = [t.split(":") for t in sys.argv[2].split(",")]
mins = [int(t[0]) for t in tiers]
assert mins == sorted(mins) and mins[0] == 0, "tiers must start at 0 and increase"
seen = 0
for i, (lo, conc, mem) in enumerate(tiers):
    hi = mins[i + 1] if i + 1 < len(mins) else float("inf")
    sub = {**d, "groups": [g for g in d["groups"] if int(lo) <= int(g["expected_n_cells"]) < hi]}
    seen += len(sub["groups"])
    (p.parent / f"group_plan_construct_tier{i}.json").write_text(json.dumps(sub, indent=2) + "\n")
    print(json.dumps({"plan": str(p), "tier": i, "min_cells": int(lo), "concurrency": conc, "memory": mem, "groups": len(sub["groups"])}))
assert seen == len(d["groups"])
PY2
    dir=$(dirname "$plan"); i=0
    for t in ${CONSTRUCT_TIERS//,/ }; do
      IFS=: read -r _ conc mem <<< "$t"
      (( $(jq '.groups | length' "$dir/group_plan_construct_tier$i.json") > 0 )) && \
        { bash "$EX/dispatch_plan_queue.sh" "$dir/group_plan_construct_tier$i.json" construct "$job" "$conc" "${CONS_CPUS:-4}" "$mem" >> "$log" 2>&1 || true; }
      i=$((i + 1))
    done
  done
fi
for plan in "$batch"/policy_v*/batch/group_plan.json; do
  [[ -f "$plan" ]] || continue
  [[ -n "${CONSTRUCT_TIERS:-}" ]] && continue
  py "$plan" "$large_cells" <<'PY' >> "$log"
import json, sys
from pathlib import Path
p = Path(sys.argv[1]); d = json.loads(p.read_text()); t = int(sys.argv[2])
for tier, keep in (("normal", lambda g: int(g["expected_n_cells"]) < t), ("large", lambda g: int(g["expected_n_cells"]) >= t)):
    sub = {**d, "groups": [g for g in d["groups"] if keep(g)]}
    (p.parent / f"group_plan_construct_{tier}.json").write_text(json.dumps(sub, indent=2) + "\n")
    print(json.dumps({"plan": str(p), "tier": tier, "groups": len(sub["groups"]), "large_cells": t}))
PY
  dir=$(dirname "$plan")
  n_large=$(jq '.groups | length' "$dir/group_plan_construct_large.json")
  if (( n_large > 0 && cons_conc > 4 )); then
    bash "$EX/dispatch_plan_queue.sh" "$dir/group_plan_construct_normal.json" construct "$job" "$((cons_conc - 4))" 4 32G >> "$log" 2>&1 &
    sleep 2  # distinct queue-log timestamp
    bash "$EX/dispatch_plan_queue.sh" "$dir/group_plan_construct_large.json" construct "$job" 2 4 64G >> "$log" 2>&1 || true
    wait || true
  else  # small allocation: run large groups one at a time after the normal queue
    bash "$EX/dispatch_plan_queue.sh" "$dir/group_plan_construct_normal.json" construct "$job" "$cons_conc" 4 32G >> "$log" 2>&1 || true
    (( n_large > 0 )) && { bash "$EX/dispatch_plan_queue.sh" "$dir/group_plan_construct_large.json" construct "$job" 1 4 64G >> "$log" 2>&1 || true; }
  fi
done

echo "== status $(date -u +%FT%TZ)" | tee -a "$log"
py "$batch" <<'PY' | tee -a "$log"
import json, glob, sys
from pathlib import Path
b = Path(sys.argv[1]); p = json.loads((b / "group_plan.json").read_text())
ids = [g["group_id"] for g in p["groups"]]
prepared = {g["group_id"] for g in p["groups"] if (Path(g["prepared_input_dir"]) / "input_manifest.json").exists()}
built, cplans = set(), {}
for plan in glob.glob(str(b / "policy_v*/batch/group_plan.json")):
    for g in json.loads(Path(plan).read_text())["groups"]:
        cplans[g["group_id"]] = g
        if (Path(g["mc2_run_dir"]) / "result_summary.json").exists():
            built.add(g["group_id"])
def last_error(root, gid, phase):
    logs = sorted(Path(root, "states", gid).glob(f"{phase}_*.log"))
    lines = [l for l in logs[-1].read_text(errors="replace").splitlines() if "Error" in l or "assert" in l] if logs else []
    return lines[-1][:240] if lines else ""
holds = []
for gid in ids:
    if gid not in prepared:
        holds.append({"group_id": gid, "stage": "prepare", "reason": last_error(b, gid, "prepare") or "not_run"})
    elif gid not in cplans:
        holds.append({"group_id": gid, "stage": "derive", "reason": "not_derived"})
    elif gid not in built:
        holds.append({"group_id": gid, "stage": "construct", "reason": last_error(Path(cplans[gid]["run_root"]).parent, gid, "construct") or "not_run"})
status = {"batch": str(b), "groups": len(ids), "prepared": len(prepared), "derived": len(cplans), "constructed": len(built),
          "not_completed": len(holds), "holds": holds}
(b / "BATCH_STATUS.json").write_text(json.dumps(status, indent=2) + "\n")
print(json.dumps({k: v for k, v in status.items() if k != "holds"}))
PY
