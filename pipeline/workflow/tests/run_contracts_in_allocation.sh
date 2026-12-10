#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Fresh existing Slurm allocation required}"
test "${SLURM_NTASKS:?Explicit ntasks required}" = 1
test "${SLURM_CPUS_PER_TASK:?Explicit CPU budget required}" -le 2
task_contract_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export AGENT2_CONTRACT_PHASE="${1:?Unique test phase label required}"
[[ "$AGENT2_CONTRACT_PHASE" =~ ^[A-Za-z0-9_]+$ ]]
shift
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$task_contract_root/tmp"
export XDG_CACHE_HOME="$task_contract_root/cache"
export XDG_DATA_HOME="$task_contract_root/cache/data"
export XDG_STATE_HOME="$task_contract_root/cache/state"
export NUMBA_CACHE_DIR="$task_contract_root/cache/numba"
export MPLCONFIGDIR="$task_contract_root/cache/matplotlib"
export METACELLS_PROCESSORS_COUNT="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMBA_NUM_THREADS="$SLURM_CPUS_PER_TASK"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR"
exec "${MC2_PYTHON:?Set MC2_PYTHON}" -u "$task_contract_root/tests/test_adapter_contract.py" "$@"
