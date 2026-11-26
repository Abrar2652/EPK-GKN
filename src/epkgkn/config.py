from __future__ import annotations
import copy
from pathlib import Path
from typing import Dict
import yaml


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def official_hsp_config(repo_root: Path, dataset: str) -> Dict:
    cfg = load_yaml(repo_root / "configs" / "hsp_official.yaml")
    return copy.deepcopy(cfg.get(dataset, {}))


def resolve_special(value, dataset: str, repo_root: Path, key: str, default=None):
    if value == "official":
        cfg = official_hsp_config(repo_root, dataset)
        if key == "total_hidden":
            return cfg.get("hidden_paths", default)
        return cfg.get(key, default)
    return value


def resolve_grid(grid: Dict, dataset: str, repo_root: Path) -> Dict:
    out = {}
    for k, vals in grid.items():
        vals = vals if isinstance(vals, list) else [vals]
        out[k] = [resolve_special(v, dataset, repo_root, k, v) for v in vals]
    return out
