#!/usr/bin/env bash
# One "lane" = one allocation working through a shared batch list. Each batch is claimed
# atomically (mkdir <batch>/.claim) so several lanes never run the same batch; a lane exits when nothing is left.
#   bash run_batch_lane.sh LIST_FILE JOB_ID PREP_CONC CONSTRUCT_CONC DERIVE_WORKERS DERIVE_MEM [WAIT_FOR_PATTERN]
# LIST_FILE: one batch root per line (in priority order). WAIT_FOR_PATTERN: optional pgrep -f pattern to wait on
# before starting (e.g. a construct queue still using this allocation).
set -euo pipefail
list=$1; job=$2; prep=$3; cons=$4; dw=$5; dm=$6; wait_for=${7:-}
EX=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# wait while any OTHER process matches (this lane's own argv contains the pattern; exclude it and its parents)
others() { pgrep -f -- "$wait_for" | grep -vx -e "$$" -e "$PPID" | while read -r p; do grep -q run_batch_lane "/proc/$p/cmdline" 2>/dev/null || echo "$p"; done; }
if [[ -n "$wait_for" ]]; then while [[ -n "$(others)" ]]; do sleep 60; done; fi
running() { squeue --me -t RUNNING -h -o '%A' | grep -Fx "$job" >/dev/null; }
# a lane on a queued allocation must not claim a batch it cannot run: wait until the job is RUNNING (or gone)
until running; do squeue --me -h -o '%A' | grep -Fx "$job" >/dev/null || { echo "allocation $job not queued or running"; exit 0; }; sleep 60; done
while read -r batch; do
  [[ -z "$batch" || "$batch" == \#* ]] && continue
  running || { echo "allocation $job not running; stop before claiming"; exit 0; }
  if mkdir "$batch/.claim" 2>/dev/null; then
    echo "{\"lane_job\":\"$job\",\"user\":\"$(whoami)\",\"claimed\":\"$(date -u +%FT%TZ)\"}" > "$batch/.claim/by.json"
    echo "== $(date -u +%FT%TZ) lane $job runs $batch"
    # stdin from /dev/null: srun inside the runner forwards stdin and would otherwise eat the rest of LIST_FILE
    bash "$EX/run_full_batch.sh" "$batch" "$job" "$prep" "$cons" "$dw" "$dm" < /dev/null || echo "runner exited non-zero for $batch"
    squeue --me -t RUNNING -h -o '%A' | grep -Fx "$job" >/dev/null || { echo "allocation $job ended"; exit 0; }
  fi
done < "$list"
echo "== $(date -u +%FT%TZ) lane $job: no unclaimed batches left"
