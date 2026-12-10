# Donor-level metacell construction at atlas scale (MetaCell-2 + mcRigor)

This repository contains the pipeline I wrote to build **metacells** (small groups of highly similar cells whose
counts are summed) from public single-cell RNA-seq data, one donor at a time, and to evaluate their quality.
It was used to build a metacell library of **2,496,292 metacells from 13,230 donor-level groups**
(CELLxGENE Census, GEO, HCA and BrainCellAtlas; mean 23.2 cells per metacell, 3.9% of cells left unassigned),
plus separate sets for organoids and for non-UMI / targeted-panel assays.

The algorithms are **not** mine: construction calls the official
[MetaCell-2](https://github.com/tanaylab/metacells) (`metacells` 0.9.5) and evaluation calls the official
[mcRigor](https://github.com/JSB-UCLA/mcRigor) (`mcRigor_DETECT`), both pinned to a git commit and never patched.
My work is everything around them: deciding what may be grouped together, reading heterogeneous sources correctly,
a depth-adaptive size rule, exporting counts without losing information, verifying every step, and running
~13k independent jobs reliably on a Slurm cluster.

## What the pipeline guarantees

| Problem in public single-cell data | What the code does |
|---|---|
| Different donors or conditions mixed in one metacell | One MC2 run per *study × donor × tissue × assay × condition* group; groups with a missing donor ID or mixed sex are held, not built. |
| Duplicated cells (CELLxGENE non-primary copies) | Only `is_primary_data == True` cells are used. |
| Normalized or corrupted counts | Every count is checked to be a finite, non-negative integer before construction; the float32 conversion MC2 needs is verified to be lossless. |
| Counts lost when summing | Metacell counts are the sum of the **original integer counts over all genes**, and per gene *assigned + unassigned = input total* is checked exactly. |
| One donor split over many files | Source-specific readers collect a group's rows across partitions and check that the gene axes are identical. |
| Very deep cells making metacells too large | Depth-adaptive size rule (below), decided from each group's own counts only, never from labels or quality scores. |
| Jobs failing half-way on a shared cluster | Every stage writes a checkpoint; a re-run resumes from the last completed stage and never overwrites an earlier attempt. Code, configuration, package versions, job ID and node are recorded with every result. |

## Depth-adaptive size rule

The official default targets 48 cells and 80,000 UMIs per metacell. For deep data (mean usable UMIs per cell × 48
above the official split bound, about 3,333 UMIs per cell) the target becomes 24 cells and
`max(80000, ceil(24 × mean UMIs per cell))` UMIs, with a 2,000-gene feature floor, a split factor of 1.25 and a minimum
pile of 2,000 cells. Shallow groups keep the official default. See `pipeline/workflow/mc2_depth_policy.py`; every group
gets a JSON record of whether the rule was active and why.

## Repository layout

```
pipeline/
  pilot_mc2/run_mc2_pilot.py      core adapter: prepare -> construct -> export (official MC2 call order,
                                  full-gene raw-count export, conservation checks, checkpoint/resume)
  metadata_export.py              per-metacell metadata (donor, disease, tissue, sex, age, majority cell type)
  pilot_mcrigor/                  the single place mcRigor_DETECT is called, and its frozen parameters
  workflow/
    mc2_depth_policy.py           depth-adaptive size rule
    derive_plan_configs_parallel.py  applies the rule to many prepared groups
    input_adapter.py              dispatches to a source-specific reader by input format
    census_partition_input.py     reader: one group spread over many CELLxGENE Census partition files
    census_fast_readers.py        faster I/O for the same reader (tested equal to the reference reader)
    bca_sidecar_input.py          reader: BrainCellAtlas files + an audited per-cell correction table
    run_group_stage.py            per-group driver (prepare / construct / evaluate), records provenance
    run_full_batch.sh, run_batch_lane.sh, dispatch_plan_queue.sh   Slurm batch orchestration
    runtime.sh, runtime_local.sh  environment for one Slurm step
    mcrigor_input.py, mcrigor_call.R, collect_results.py           mcRigor input bundles, call, summary scores
    select_stratified_mcrigor_sample.py   stratified choice of groups to evaluate, fixed before seeing results
    tests/                        synthetic-data tests of the adapter, input preparation and mcRigor interface
                                  (run_all.sh runs the suite)
    snapshots/                    frozen config and earlier adapter versions used by the tests
examples/
  synthetic_demo.py, run_demo.sh, config_base.json   runnable end-to-end demo on synthetic data
  expected_summary.json           output of the demo run shown below
environment/
  python_requirements.lock.txt    pinned Python packages (with hashes)
  r_package_lock.tsv              pinned R packages
```

The production code is published as it was run. Site-specific paths were replaced by environment variables
(`MC2_PYTHON`, `MC2_RSCRIPT`, `MC2_R_LIBS`, `MC2_SITE_ENV`, `METACELLS_REPO`, `MCRIGOR_REPO`, `BCA_CSR_CACHE`,
`MC2_REQUIRED_ACCOUNT`); no algorithmic code was changed. Some fields (e.g. `eligible_for_oca`) are internal release flags of the project this library was built for.
No data are included.

## Quick start: synthetic demo

```bash
# 1. Python 3.11 environment with the pinned packages
python3.11 -m venv mc2env && mc2env/bin/pip install --require-hashes -r environment/python_requirements.lock.txt
# 2. Clean checkout of MetaCell-2 at the pinned commit (the code verifies the installed package matches it)
git clone https://github.com/tanaylab/metacells repositories/metacells
git -C repositories/metacells checkout 5139dabe2538d5b13104779e0a5c2ef27d56006a
# 3. Run inside a Slurm allocation (one task)
MC2_PYTHON=$PWD/mc2env/bin/python srun --ntasks=1 --cpus-per-task=4 --mem=16G bash examples/run_demo.sh
```

The demo simulates one donor (3,000 cells, 4,000 genes, 4 cell types, about 6,000 UMIs per cell), applies the
production size rule, runs the official MC2 functions in the production order, exports full-gene raw counts and checks
conservation. It writes `examples/output/summary.json`. Result of our run (`examples/expected_summary.json`; 4 CPUs):

| | |
|---|---|
| Depth rule | active (mean 6,343 usable UMIs per cell): target 24 cells / 152,244 UMIs |
| Metacells | 175 (median 17 cells, range 12–27); 26 of 3,000 cells (0.9%) unassigned |
| Construction genes | 3,964 of 4,000 (36 MT- or never-detected genes excluded from construction, kept in the export) |
| Checks | each cell in at most one metacell; per-gene assigned + unassigned = input total; integer counts; full gene axis |
| Label purity (synthetic truth) | 175 / 175 metacells ≥ 0.8 |

### Tests

```bash
git clone https://github.com/JSB-UCLA/mcRigor repositories/mcRigor
git -C repositories/mcRigor checkout c70cd6f8a0beeaabec76e49abdaff814ab531efa
# R 4.5.2 with mcRigor 1.0 and Seurat 5 (versions in environment/r_package_lock.tsv)
MC2_PYTHON=... MC2_RSCRIPT=... srun --ntasks=1 --cpus-per-task=2 --mem=8G bash pipeline/workflow/tests/run_all.sh
```

27 tests on synthetic fixtures (no real data): 26 pass and 1 is skipped. The skipped test is a historical change-control
check that compares the adapter with a frozen earlier version; it no longer applies after a later, deliberate interface
change (the reason is recorded in the skip message).

## Evaluation

Quality was evaluated with the official `mcRigor_DETECT` on a stratified sample of groups chosen before any result was
seen (`select_stratified_mcrigor_sample.py`), reporting per group the fraction of metacells mcRigor flags as
heterogeneous ("dubious"), the zero rate and its summary score (`collect_results.py`). Published cell-type labels are
used only as a secondary check (label purity), never to build or filter metacells.

## Citation of the underlying methods

- Ben-Kiki O. *et al.* Metacell-2: a divide-and-conquer metacell algorithm for scalable scRNA-seq analysis.
  *Genome Biology* 23, 100 (2022). https://doi.org/10.1186/s13059-022-02667-1
- Liu P. & Li J. J. mcRigor: a statistical method to enhance the rigor of metacell partitioning in single-cell data
  analysis. *Nature Communications* 16, 8602 (2025). https://doi.org/10.1038/s41467-025-63626-5
