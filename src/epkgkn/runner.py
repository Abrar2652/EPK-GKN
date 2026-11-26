from __future__ import annotations

import json
import os
import traceback
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import yaml

from .config import load_yaml, official_hsp_config, resolve_grid, resolve_special
from .core import FeatureSpec
from .data import get_split, load_dataset
from .training import run_gnn_experiment, run_kernel_experiment


def choose_device(requested="auto"):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _feature_spec(job: Dict, dataset: str, seed: int, repo_root: Path, sweep: Dict) -> FeatureSpec:
    f = dict(job.get("feature", {}))
    f.update({k: v for k, v in sweep.items() if k in FeatureSpec.__dataclass_fields__})
    cutoff = f.get("cutoff", 10)
    if cutoff == "official":
        cutoff = official_hsp_config(repo_root, dataset).get("cutoff", 10)
        # Controlled comparison uses the same finite coordinate system for HSP and EPK.
        # The public HSP config uses no cutoff for a few social datasets; cap both methods at 20
        # there so that placement/evidence is the only representation difference.
        if cutoff is None:
            cutoff = 20
    f["cutoff"] = cutoff
    normalize_graph = f.get("normalize_graph", True)
    if normalize_graph == "official":
        # HSP-GKN calls this norm_attr: row-wise L2 normalization of the flattened
        # graph feature vector. Apply the same dataset-specific choice to HSP and EPK.
        normalize_graph = bool(official_hsp_config(repo_root, dataset).get("norm_attr", True))
    f["normalize_graph"] = bool(normalize_graph)
    f.setdefault("seed", seed)
    # YAML lists need tuples for the dataclass's semantic representation.
    if "structural" in f and isinstance(f["structural"], list):
        f["structural"] = tuple(f["structural"])
    return FeatureSpec(**f)


def run_row(row: Dict, repo_root: Path, device="auto") -> Dict:
    suite_path = repo_root / row["suite_config"]
    cfg = load_yaml(suite_path)
    job = cfg["jobs"][int(row["job_index"])]
    dataset = row["dataset"]
    seed = int(row["seed"])
    fold = int(row["fold"])
    sweep = json.loads(row.get("sweep_json", "{}") or "{}")
    bundle = load_dataset(dataset, repo_root / "data")
    split = get_split(bundle, fold=fold, seed=seed)
    dev = choose_device(device)
    grid = resolve_grid(job.get("grid", {}), dataset, repo_root)

    # Inject official reference values into grid if requested implicitly.
    if job.get("use_official_reference", False):
        off = official_hsp_config(repo_root, dataset)
        for key, offkey in [("lr", "lr"), ("weight_decay", "weight_decay"), ("dropout", "dropout"), ("norm", "norm"), ("total_hidden", "hidden_paths")]:
            if key not in grid and offkey in off:
                grid[key] = [off[offkey]]

    if job["kind"] == "kernel":
        spec = _feature_spec(job, dataset, seed, repo_root, sweep)
        cache_root = repo_root / "cache" / ("efficiency_fresh" if bool(job.get("fresh_cache", False)) else "features")
        if bool(job.get("fresh_cache", False)):
            cache_root = cache_root / cfg.get("suite", suite_path.stem) / job["name"] / f"fold{fold}_seed{seed}"
        result = run_kernel_experiment(
            bundle, split, spec, grid, cache_root, dev, seed,
            post_pool=bool(job.get("post_pool", False)),
            force_rebuild_features=bool(job.get("fresh_cache", False)),
        )
        result["feature_spec"] = spec.__dict__
    elif job["kind"] in {"gin", "pna", "gps", "graphgps"}:
        fresh_posenc = bool(job.get("fresh_posenc", False))
        pos_root = repo_root / "cache" / ("efficiency_posenc" if fresh_posenc else "posenc")
        if fresh_posenc:
            pos_root = pos_root / cfg.get("suite", suite_path.stem) / job["name"] / f"fold{fold}_seed{seed}"
        bucket = dataset in set(job.get("size_bucketed_datasets", []) or [])
        result = run_gnn_experiment(
            bundle, split, job["kind"], grid, dev, seed, pos_root, force_rebuild_posenc=fresh_posenc,
            bucket_by_size=bucket,
        )
    else:
        raise ValueError(f"Unknown job kind: {job['kind']}")

    result.update({
        "suite": cfg.get("suite", suite_path.stem),
        "dataset": dataset,
        "model": job["name"],
        "kind": job["kind"],
        "fold": fold,
        "seed": seed,
        "sweep": sweep,
        "metric": bundle.metric,
        "task_type": bundle.task_type,
        "device": str(dev),
    })
    return result
