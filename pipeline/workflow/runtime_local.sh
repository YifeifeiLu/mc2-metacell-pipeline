#!/usr/bin/env bash
# Speed variant of runtime.sh.
# Sources the unchanged runtime.sh, then moves only cache/temp directories to node-local /tmp.
# Python environment, packages, inputs, configs and outputs are unchanged; numba caches contain
# compiled machine code only, so results must be identical (verified by the speed test).
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/runtime.sh"
node_cache="/tmp/${USER}_mc2_cache_${SLURM_JOB_ID}"
mkdir -p "$node_cache"
(
  flock -x 9
  if [ ! -e "$node_cache/.seeded" ]; then
    # Seed once per node from the shared cache (read-only copy); later tasks reuse the local copy.
    cp -a "$NUMBA_CACHE_DIR/." "$node_cache/numba/" 2>/dev/null || mkdir -p "$node_cache/numba"
    touch "$node_cache/.seeded"
  fi
) 9>"$node_cache/.lock"
task_tmp="$node_cache/tmp_${SLURM_STEP_ID:-x}_$$"
mkdir -p "$task_tmp" "$node_cache/matplotlib"
export NUMBA_CACHE_DIR="$node_cache/numba" TMPDIR="$task_tmp" MPLCONFIGDIR="$node_cache/matplotlib"
export MC2_RUNTIME_VARIANT="node_local_cache_v1"
