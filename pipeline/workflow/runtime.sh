#!/usr/bin/env bash
# Source only inside a freshly checked existing allocation. No job ID stored.
set -euo pipefail
: "${SLURM_JOB_ID:?Fresh allocation required}"
test "${SLURM_NTASKS:?}" = 1
test "${SLURM_CPUS_PER_TASK:?}" -ge 1
test "$SLURM_CPUS_PER_TASK" -le 8
task_runtime_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$task_runtime_root/tmp" XDG_CACHE_HOME="$task_runtime_root/cache"
export XDG_DATA_HOME="$task_runtime_root/cache/data" XDG_STATE_HOME="$task_runtime_root/cache/state"
export NUMBA_CACHE_DIR="$task_runtime_root/cache/numba" MPLCONFIGDIR="$task_runtime_root/cache/matplotlib"
export METACELLS_PROCESSORS_COUNT="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK" NUMBA_NUM_THREADS="$SLURM_CPUS_PER_TASK"
if [[ -n "${MC2_SITE_ENV:-}" ]]; then source "$MC2_SITE_ENV"; fi  # optional site-specific compiler/library paths
: "${MC2_PYTHON:?Set MC2_PYTHON to the pinned Python 3.11 interpreter (see environment/)}"
: "${MC2_RSCRIPT:?Set MC2_RSCRIPT to the Rscript of the pinned R 4.5.2 install}"
export AGENT2_RSCRIPT="$MC2_RSCRIPT"
export R_LIBS_USER="${MC2_R_LIBS:-}"
export RETICULATE_PYTHON="$MC2_PYTHON"
export AGENT2_PYTHON="$RETICULATE_PYTHON"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR"
