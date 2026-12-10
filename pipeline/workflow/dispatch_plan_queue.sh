#!/usr/bin/env bash
# Run independent groups from one frozen plan as a bounded Slurm step queue.
# This changes orchestration only; run_group_stage.py remains the sole stage entry.
set -euo pipefail

if [[ $# -ne 6 ]]; then
  echo "usage: $0 PLAN PHASE JOB_ID CONCURRENCY CPUS_PER_TASK MEMORY" >&2
  exit 2
fi

plan=$(realpath "$1")
phase=$2
job_id=$3
concurrency=$4
cpus=$5
memory=$6
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# Optional runtime variant: runtime.sh (default, shared caches) or runtime_local.sh
# (same environment; numba/tmp caches on node-local /tmp; verified identical outputs).
runtime_script=${MC2_RUNTIME:-runtime.sh}
[[ "$runtime_script" == "runtime.sh" || "$runtime_script" == "runtime_local.sh" ]]
[[ -z "${CENSUS_READER:-}" || "$CENSUS_READER" == "reference" || "$CENSUS_READER" == "fast" ]]

[[ -f "$plan" ]]
[[ "$phase" =~ ^(prepare|construct|evaluate)$ ]]
[[ "$job_id" =~ ^[0-9]+$ ]]
[[ "$concurrency" =~ ^[1-9][0-9]*$ ]]
[[ "$cpus" =~ ^[1-9][0-9]*$ ]]
case "$phase" in
  prepare) [[ "$cpus" -le 2 ]] ;;
  construct) [[ "$cpus" -le 8 ]] ;;
  evaluate) [[ "$cpus" -le 4 ]] ;;
esac

# Freshly verify the caller-supplied allocation instead of persisting a job ID.
squeue --me -t RUNNING -h -o '%A' | grep -Fx "$job_id" >/dev/null
batch_root=$(jq -r '.batch_root' "$plan")
[[ -d "$batch_root" ]]
mkdir -p "$batch_root/queue_logs"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
log="$batch_root/queue_logs/${phase}_${stamp}.log"

jq -r '.groups[].group_id' "$plan" |
  xargs -P "$concurrency" -I{} srun --jobid="$job_id" --overlap --nodes=1 --ntasks=1 \
    --cpus-per-task="$cpus" --mem="$memory" bash -lc \
    'source "$1/$5"; exec "$AGENT2_PYTHON" "$1/run_group_stage.py" "$2" "$3" "$4"' \
    _ "$root" "$plan" {} "$phase" "$runtime_script" 2>&1 | tee "$log"
