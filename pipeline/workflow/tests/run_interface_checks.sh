#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Fresh allocation required}"
test "${SLURM_NTASKS:?}" = 1
test "${SLURM_CPUS_PER_TASK:?}" -le 2
task_io_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export AGENT2_INTERFACE_PHASE="${1:?Unique phase required}"
[[ "$AGENT2_INTERFACE_PHASE" =~ ^[A-Za-z0-9_]+$ ]]
shift
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$task_io_root/tmp" XDG_CACHE_HOME="$task_io_root/cache"
export XDG_DATA_HOME="$task_io_root/cache/data" XDG_STATE_HOME="$task_io_root/cache/state"
export NUMBA_CACHE_DIR="$task_io_root/cache/numba" MPLCONFIGDIR="$task_io_root/cache/matplotlib"
export METACELLS_PROCESSORS_COUNT="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK" NUMBA_NUM_THREADS="$SLURM_CPUS_PER_TASK"
if [[ -n "${MC2_SITE_ENV:-}" ]]; then source "$MC2_SITE_ENV"; fi  # optional site-specific compiler/library paths
: "${MC2_PYTHON:?Set MC2_PYTHON to the pinned Python 3.11 interpreter (see environment/)}"
: "${MC2_RSCRIPT:?Set MC2_RSCRIPT to the Rscript of the pinned R 4.5.2 install}"
export AGENT2_RSCRIPT="$MC2_RSCRIPT"
export R_LIBS_USER="${MC2_R_LIBS:-}"
export RETICULATE_PYTHON="$MC2_PYTHON"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR"
if [[ "${AGENT2_INPUT_TESTS:-0}" = 1 ]]; then
  exec "$MC2_PYTHON" -u "$task_io_root/tests/test_input_preparation.py" "$@"
fi
exec "$MC2_PYTHON" -u "$task_io_root/tests/test_mcrigor_interface.py" "$@"
