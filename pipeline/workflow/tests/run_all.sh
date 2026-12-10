#!/usr/bin/env bash
# Run the synthetic-data regression suite inside a Slurm allocation (1 task, <=2 CPUs), e.g.
#   srun --jobid=<JOBID> --overlap --ntasks=1 --cpus-per-task=2 --mem=8G bash pipeline/workflow/tests/run_all.sh
# Needs MC2_PYTHON, MC2_RSCRIPT (R with mcRigor + Seurat, see environment/), optional MC2_R_LIBS / MC2_SITE_ENV,
# METACELLS_REPO and MCRIGOR_REPO (clean checkouts of tanaylab/metacells and JSB-UCLA/mcRigor at the pinned commits).
# Reads no real data.
set -euo pipefail
workflow=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export METACELLS_REPO="${METACELLS_REPO:-$workflow/../../repositories/metacells}"
export MCRIGOR_REPO="${MCRIGOR_REPO:-$workflow/../../repositories/mcRigor}"
source "$workflow/runtime.sh"
# Each run records its runtime/results in validation/; the tests refuse to overwrite an earlier record.
if [[ -e "$workflow/validation" ]]; then mv "$workflow/validation" "$workflow/validation.previous.$(date -u +%Y%m%dT%H%M%SZ)"; fi
mkdir -p "$workflow/validation"
cd "$workflow/tests"
exec "$MC2_PYTHON" -u run_revision_regression.py
