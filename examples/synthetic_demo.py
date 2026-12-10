"""End-to-end demo on synthetic data: depth rule -> official MetaCell-2 -> full-gene raw-count export -> checks.

What is production code and what is not:
  * The size rule is the production function `derive()` from `pipeline/workflow/mc2_depth_policy.py`, called with
    the production flags.
  * Count validation and argument resolution reuse `check_counts()` / `effective_arguments()` from the production
    adapter `pipeline/pilot_mc2/run_mc2_pilot.py`.
  * The MetaCell-2 calls below follow the same order and arguments as `construct()` in that adapter. The production
    entry point additionally binds every input to hash-checked provenance records (source READY files, run
    authorizations, sample manifests); those records do not exist for synthetic data, so this demo calls the
    official functions directly instead of going through `construct()`.
  * The export (sum of original integer counts per metacell over ALL genes) and the conservation checks mirror
    `export_project_outputs()` in compact form.

Usage (inside a Slurm allocation, 1 task): see examples/run_demo.sh.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

REPO = Path(__file__).resolve().parents[1]
WORKFLOW = REPO / "pipeline" / "workflow"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


policy = load("mc2_depth_policy", WORKFLOW / "mc2_depth_policy.py")
adapter = policy.adapter  # the production MC2 adapter, loaded by the policy module itself
mc = adapter.mc


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def synthetic_counts(n_cells: int, n_genes: int, n_types: int, mean_umis: float, seed: int) -> ad.AnnData:
    """Negative-binomial counts with one marker program per cell type, plus MT- genes and all-zero genes."""
    rng = np.random.default_rng(seed)
    base = rng.gamma(shape=0.6, scale=1.0, size=n_genes)
    programs = np.tile(base, (n_types, 1))
    markers = rng.choice(n_genes - 60, size=(n_types, 80), replace=False)
    for t in range(n_types):
        programs[t, markers[t]] *= rng.uniform(4, 12, size=80)
    programs[:, -10:] = 0.0                      # 10 genes never detected -> excluded by the official step
    programs /= programs.sum(axis=1, keepdims=True)
    cell_type = rng.integers(0, n_types, size=n_cells)
    depth = rng.lognormal(mean=np.log(mean_umis), sigma=0.35, size=n_cells)
    mu = programs[cell_type] * depth[:, None]
    dispersion = 5.0
    counts = rng.negative_binomial(dispersion, dispersion / (dispersion + mu))
    genes = [f"GENE{i:05d}" for i in range(n_genes)]
    for i in range(13):                          # mitochondrial genes -> excluded by the MT-.* pattern
        genes[n_genes - 60 + i] = f"MT-SYN{i}"
    obs = pd.DataFrame({"donor_ID": "donor1", "sample_ID": "sample1", "disease": "normal",
                        "cell_type": [f"type_{t}" for t in cell_type]},
                       index=[f"cell{i:06d}" for i in range(n_cells)])
    var = pd.DataFrame({"ens": [f"ENSSYN{i:011d}" for i in range(n_genes)]}, index=genes)
    X = sparse.csr_matrix(counts.astype(np.float32))
    X.sort_indices()
    return ad.AnnData(X=X, obs=obs, var=var)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=REPO / "examples" / "output")
    p.add_argument("--cells", type=int, default=3000)
    p.add_argument("--genes", type=int, default=4000)
    p.add_argument("--types", type=int, default=4)
    p.add_argument("--mean-umis", type=float, default=6000.0)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)      # never overwrite an earlier run

    # 1. Prepared input contract: full_gene_raw_input.h5ad + input_manifest.json
    prepared = out / "prepared"
    prepared.mkdir()
    raw = synthetic_counts(a.cells, a.genes, a.types, a.mean_umis, a.seed)
    raw_path = prepared / "full_gene_raw_input.h5ad"
    raw.write_h5ad(raw_path)
    (prepared / "input_manifest.json").write_text(json.dumps(
        {"raw_input_sha256": sha256(raw_path), "n_cells": raw.n_obs, "n_genes": raw.n_vars,
         "source": "synthetic", "seed": a.seed}, indent=2) + "\n")

    # 2. Size rule: production derive() with the production flags
    base_config = REPO / "examples" / "config_base.json"
    derived_config = out / "config_derived.json"
    evidence = policy.derive(base_config, prepared, derived_config, out / "policy_evidence.json",
                             min_genes=2000, mode="mean", target_cells=24, downsample_quantile=0.25, guard=True,
                             split_factor=1.25, feature_guard=True, min_pile_size=2000)
    config = json.loads(derived_config.read_text())

    # 3. Official MetaCell-2 construction (same order and arguments as construct() in the adapter)
    raw = ad.read_h5ad(raw_path)
    raw.X = adapter.check_counts(raw.X)          # integer, finite, non-negative, canonical CSR
    working = raw.copy()
    working.X = working.X.astype(np.float32)
    assert np.array_equal(working.X.data, raw.X.data), "float32 conversion must be lossless"
    mc.pl.set_max_parallel_piles(config["parallelism"]["max_parallel_piles"])
    arguments = {"exclude_genes": adapter.effective_arguments(mc.pl.exclude_genes, config["preprocessing"]["exclude_genes_kwargs"]),
                 "divide_and_conquer_pipeline": adapter.effective_arguments(mc.pl.divide_and_conquer_pipeline, config["construction_kwargs"]),
                 "collect_metacells": adapter.effective_arguments(mc.pl.collect_metacells, config["collection_kwargs"])}
    (out / "effective_arguments.json").write_text(json.dumps(arguments, indent=2, default=str) + "\n")
    mc.pl.exclude_genes(working, **config["preprocessing"]["exclude_genes_kwargs"])
    working.obs["excluded_cell"] = False         # no cell filtering inside a group
    clean = mc.pl.extract_clean_data(working, name="synthetic.clean")
    assert clean.obs_names.equals(raw.obs_names)
    mc.pl.mark_lateral_genes(clean, lateral_gene_names=config["preprocessing"]["lateral_genes"])
    mc.pl.mark_noisy_genes(clean, noisy_gene_names=config["preprocessing"]["noisy_genes"])
    mc.pl.divide_and_conquer_pipeline(clean, **config["construction_kwargs"])
    native = mc.pl.collect_metacells(clean, **config["collection_kwargs"])

    # 4. Export: sum ORIGINAL integer counts of each metacell's members over the FULL gene axis
    membership = clean.obs["metacell"].to_numpy().astype(np.int64)   # -1 = outlier (unassigned)
    n_mc = int(membership.max()) + 1
    assert n_mc == native.n_obs
    assigned = membership >= 0
    indicator = sparse.csr_matrix((np.ones(assigned.sum(), dtype=np.int64),
                                   (membership[assigned], np.flatnonzero(assigned))), shape=(n_mc, raw.n_obs))
    mc_counts = (indicator @ raw.X).tocsr()                          # metacells x all genes, int64
    outlier_counts = np.asarray(raw.X[~assigned].sum(axis=0)).ravel()
    exported = ad.AnnData(X=mc_counts, var=raw.var.copy(),
                          obs=pd.DataFrame(index=[f"synthetic::donor1::MC{i:04d}" for i in range(n_mc)]))
    sizes = np.bincount(membership[assigned], minlength=n_mc)
    exported.obs["n_cells"] = sizes
    labels = raw.obs["cell_type"].to_numpy()
    purity, majority = [], []
    for i in range(n_mc):
        values, counts = np.unique(labels[membership == i], return_counts=True)
        majority.append(values[counts.argmax()])
        purity.append(counts.max() / counts.sum())
    exported.obs["majority_cell_type"] = majority
    exported.obs["label_purity"] = purity
    exported.write_h5ad(out / "metacells_full_gene_raw_counts.h5ad")
    pd.DataFrame({"cell": raw.obs_names, "metacell": membership}).to_csv(out / "cell_membership.tsv", sep="\t", index=False)

    # 5. Checks
    input_totals = np.asarray(raw.X.sum(axis=0)).ravel()
    checks = {
        "every_cell_in_at_most_one_metacell": bool(indicator.sum(axis=0).max() <= 1),
        "per_gene_conservation_assigned_plus_outliers_equals_input": bool(
            np.array_equal(np.asarray(mc_counts.sum(axis=0)).ravel() + outlier_counts, input_totals)),
        "exported_counts_are_integers": mc_counts.dtype.kind == "i",
        "full_gene_axis_kept": exported.n_vars == raw.n_vars,
        "mt_and_zero_genes_excluded_from_construction_only": int(raw.n_vars - clean.n_vars),
    }
    summary = {
        "input_cells": int(raw.n_obs), "input_genes": int(raw.n_vars), "construction_genes": int(clean.n_vars),
        "mean_usable_umis_per_cell": evidence["mean_usable_cell_UMIs"],
        "depth_rule_active": evidence["active"], "target_metacell_umis": config["construction_kwargs"]["target_metacell_umis"],
        "target_metacell_size": config["construction_kwargs"]["target_metacell_size"],
        "metacells": n_mc, "unassigned_cells": int((~assigned).sum()),
        "unassigned_fraction": float((~assigned).mean()),
        "cells_per_metacell_median": float(np.median(sizes)), "cells_per_metacell_min": int(sizes.min()),
        "cells_per_metacell_max": int(sizes.max()),
        "metacells_with_label_purity_ge_0.8": f"{int((np.array(purity) >= 0.8).sum())}/{n_mc}",
        "checks": checks,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    assert all(v for k, v in checks.items() if isinstance(v, bool)), "a check failed"


if __name__ == "__main__":
    main()
