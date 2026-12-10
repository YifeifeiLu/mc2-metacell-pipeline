#!/usr/bin/env bash
# Run the synthetic demo inside an existing Slurm allocation, e.g.
#   srun --jobid=<JOBID> --overlap --ntasks=1 --cpus-per-task=4 --mem=16G bash examples/run_demo.sh
# Requires: MC2_PYTHON (Python 3.11 env with environment/python_requirements.lock.txt installed) and a clean
# checkout of tanaylab/metacells at the pinned commit (METACELLS_REPO, default: repositories/metacells).
set -euo pipefail
: "${SLURM_JOB_ID:?Run inside a Slurm allocation}"
test "${SLURM_NTASKS:?}" = 1
: "${MC2_PYTHON:?Set MC2_PYTHON to the pinned Python 3.11 interpreter}"
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export METACELLS_REPO="${METACELLS_REPO:-$repo_root/repositories/metacells}"
cpus="${SLURM_CPUS_PER_TASK:-1}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export METACELLS_PROCESSORS_COUNT="$cpus" OMP_NUM_THREADS="$cpus" OPENBLAS_NUM_THREADS="$cpus" MKL_NUM_THREADS="$cpus"
export NUMEXPR_NUM_THREADS="$cpus" NUMBA_NUM_THREADS="$cpus"
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/mc2_demo_numba_${SLURM_JOB_ID}"
exec "$MC2_PYTHON" -u "$repo_root/examples/synthetic_demo.py" "$@"
