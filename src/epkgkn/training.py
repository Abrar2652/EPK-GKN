from __future__ import annotations

import copy
import itertools
import json
import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import psutil
import resource
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

from .core import (
    FeatureSpec, GraphFeatures, allocate_template_channels, build_graph_features,
    load_feature_cache, pad_feature_collection, save_feature_cache,
)
from .data import DatasetBundle, get_split, pyg_subset, add_cached_laplacian_pe
from .models import HierarchicalTemplateNet, GINBaseline, PNABaseline, GPSBaseline


def _sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peak_rss_bytes() -> int:
    # Linux ru_maxrss is KiB; macOS is bytes. Cluster target is Linux.
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if os.uname().sysname == "Darwin":
        return value
    return value * 1024


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def maximize_metric(metric: str) -> bool:
    return metric != "mae"


def metric_value(metric: str, y_true: np.ndarray, y_score: np.ndarray) -> float:
    # A diverged model (NaN/inf logits) must not abort the whole task: score it NaN so the
    # epoch/candidate is treated as "not improved" and the last finite checkpoint is kept.
    if not np.isfinite(np.asarray(y_score, dtype=float)).all():
        return float("nan")
    if metric == "accuracy":
        pred = y_score.argmax(axis=1)
        return float(accuracy_score(y_true.reshape(-1), pred))
    if metric == "rocauc":
        yt = y_true.reshape(-1)
        ys = y_score.reshape(-1)
        mask = ~np.isnan(yt)
        if len(np.unique(yt[mask])) < 2:
            return float("nan")
        return float(roc_auc_score(yt[mask], ys[mask]))
    if metric == "ap":
        vals = []
        yt = np.asarray(y_true)
        ys = np.asarray(y_score)
        if yt.ndim == 1:
            yt, ys = yt[:, None], ys[:, None]
        for j in range(yt.shape[1]):
            mask = ~np.isnan(yt[:, j])
            if mask.sum() == 0 or len(np.unique(yt[mask, j])) < 2:
                continue
            vals.append(average_precision_score(yt[mask, j], ys[mask, j]))
        return float(np.mean(vals)) if vals else float("nan")
    if metric == "mae":
        return float(np.nanmean(np.abs(np.asarray(y_true) - np.asarray(y_score))))
    raise ValueError(metric)


def compute_loss(task_type: str, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if task_type == "multiclass":
        return nn.functional.cross_entropy(logits, y.long().view(-1))
    if task_type in {"binary", "multilabel"}:
        y = y.float().reshape_as(logits)
        mask = ~torch.isnan(y)
        if not mask.any():
            return logits.sum() * 0
        return nn.functional.binary_cross_entropy_with_logits(logits[mask], y[mask])
    if task_type == "regression":
        y = y.float().reshape_as(logits)
        mask = ~torch.isnan(y)
        return nn.functional.l1_loss(logits[mask], y[mask])
    raise ValueError(task_type)


def expand_grid(grid: Dict[str, Sequence]) -> List[Dict[str, object]]:
    if not grid:
        return [{}]
    keys = list(grid)
    vals = [v if isinstance(v, (list, tuple)) else [v] for v in (grid[k] for k in keys)]
    return [dict(zip(keys, combo)) for combo in itertools.product(*vals)]


def _feature_cache_path(cache_root: Path, bundle: DatasetBundle, spec: FeatureSpec) -> Path:
    return cache_root / bundle.name / f"features_{spec.cache_key()}.pt"


def get_or_build_features(bundle: DatasetBundle, spec: FeatureSpec, cache_root: Path, force_rebuild: bool = False) -> Tuple[List[GraphFeatures], float, bool]:
    """Race-safe cache builder using an advisory file lock on Unix clusters."""
    path = _feature_cache_path(cache_root, bundle, spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    t0 = time.perf_counter()
    if path.exists() and not force_rebuild:
        return load_feature_cache(path), time.perf_counter() - t0, True

    lock_f = open(lock_path, "a+")
    try:
        try:
            import fcntl
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        except Exception:
            pass
        if path.exists() and not force_rebuild:
            return load_feature_cache(path), time.perf_counter() - t0, True
        if force_rebuild and path.exists():
            path.unlink()
        feats = [build_graph_features(rec, spec) for rec in bundle.records]
        save_feature_cache(path, feats)
        return feats, time.perf_counter() - t0, False
    finally:
        try:
            import fcntl
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        lock_f.close()


def _slice_blocks(blocks: Dict[int, torch.Tensor], idx: torch.Tensor, device: torch.device) -> Dict[int, torch.Tensor]:
    return {r: x[idx].to(device, non_blocking=True) for r, x in blocks.items()}


def _kernel_predict(model, blocks, pooled, indices: np.ndarray, device, batch_size=256):
    model.eval()
    outputs = []
    with torch.no_grad():
        for s in range(0, len(indices), batch_size):
            ids = torch.as_tensor(indices[s:s + batch_size], dtype=torch.long)
            b = _slice_blocks(blocks, ids, device)
            p = pooled[ids].to(device) if pooled is not None else None
            outputs.append(model(b, p).detach().cpu())
    return torch.cat(outputs, dim=0) if outputs else torch.empty((0, 1))


def _kernel_train_candidate(
    bundle: DatasetBundle, blocks: Dict[int, torch.Tensor], pooled: torch.Tensor,
    path_counts: Dict[int, int], split: Dict[str, np.ndarray], hp: Dict[str, object],
    use_post_pool: bool, device: torch.device, seed: int,
) -> Dict[str, object]:
    set_seed(seed)
    total_hidden = int(hp.get("total_hidden", 400))
    channels = allocate_template_channels(path_counts, total_hidden)
    block_dims = {r: int(x.shape[1]) for r, x in blocks.items() if r in channels}
    hidden1 = int(hp.get("hidden1", max(64, sum(channels.values()) // 2)))
    hidden2 = int(hp.get("hidden2", max(32, sum(channels.values()) // 4)))
    pooled_dim = int(pooled.shape[1]) if use_post_pool else 0
    model = HierarchicalTemplateNet(
        block_dims, channels, bundle.output_dim,
        hidden_dims=(hidden1, hidden2),
        dropout=float(hp.get("dropout", 0.2)), norm=str(hp.get("norm", "batch_norm")),
        pooled_dim=pooled_dim, pooled_projection=int(hp.get("pooled_projection", 64 if use_post_pool else 0)),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(hp.get("lr", 1e-3)), weight_decay=float(hp.get("weight_decay", 1e-4)))
    epochs = int(hp.get("epochs", 300))
    patience = int(hp.get("patience", 50))
    batch_size = int(hp.get("batch_size", 128))
    train_idx = np.asarray(split["train"], dtype=int)
    val_idx = np.asarray(split["val"], dtype=int)
    y = bundle.y

    best = -float("inf") if maximize_metric(bundle.metric) else float("inf")
    best_state = None
    best_epoch = -1
    history = []
    no_improve = 0
    _sync(device)
    t0 = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        order = np.random.default_rng(seed + epoch).permutation(train_idx)
        total_loss = 0.0
        for s in range(0, len(order), batch_size):
            ids_np = order[s:s + batch_size]
            if len(ids_np) == 1 and len(order) > 1:
                # A trailing single-graph mini-batch cannot pass BatchNorm in training mode;
                # skip it (the shuffled order changes every epoch, so no graph is excluded overall).
                continue
            ids = torch.as_tensor(ids_np, dtype=torch.long)
            b = _slice_blocks(blocks, ids, device)
            p = pooled[ids].to(device) if use_post_pool else None
            target = y[ids].to(device)
            opt.zero_grad(set_to_none=True)
            out = model(b, p)
            loss = compute_loss(bundle.task_type, out, target)
            loss.backward()
            opt.step()
            total_loss += float(loss.detach().cpu()) * len(ids_np)

        val_logits = _kernel_predict(model, blocks, pooled if use_post_pool else None, val_idx, device, batch_size)
        val_score = metric_value(bundle.metric, y[val_idx].cpu().numpy(), val_logits.numpy())
        _sync(device)
        history.append({"epoch": epoch, "loss": total_loss / max(len(train_idx), 1), "val": val_score,
                        "elapsed_seconds": time.perf_counter() - t0})
        improved = (val_score > best) if maximize_metric(bundle.metric) else (val_score < best)
        if np.isfinite(val_score) and improved:
            best = val_score
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            break

    _sync(device)
    train_seconds = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"model": model, "val_metric": float(best), "best_epoch": best_epoch,
            "history": history, "train_seconds": train_seconds, "epochs_ran": len(history),
            "param_count": sum(p.numel() for p in model.parameters()), "channels": channels}


def run_kernel_experiment(
    bundle: DatasetBundle, split: Dict[str, np.ndarray], feature_spec: FeatureSpec,
    grid: Dict[str, Sequence], cache_root: Path, device: torch.device, seed: int,
    post_pool: bool = False, force_rebuild_features: bool = False,
) -> Dict[str, object]:
    process = psutil.Process(os.getpid())
    rss0 = process.memory_info().rss
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    cache_path = _feature_cache_path(cache_root, bundle, feature_spec)
    feats, cache_seconds, cache_hit = get_or_build_features(bundle, feature_spec, cache_root, force_rebuild_features)
    blocks, pooled, counts = pad_feature_collection(feats)
    prep_sum = float(sum(f.preprocessing_seconds for f in feats))
    rss_after_prep = process.memory_info().rss

    candidates = []
    best_candidate = None
    for i, hp in enumerate(expand_grid(grid)):
        cand = _kernel_train_candidate(bundle, blocks, pooled, counts, split, hp, post_pool, device, seed + i * 1009)
        candidates.append({k: v for k, v in cand.items() if k != "model"} | {"hp": hp})
        if best_candidate is None:
            best_candidate = cand | {"hp": hp}
        else:
            better = cand["val_metric"] > best_candidate["val_metric"] if maximize_metric(bundle.metric) else cand["val_metric"] < best_candidate["val_metric"]
            if better:
                best_candidate = cand | {"hp": hp}

    model = best_candidate["model"]
    _sync(device)
    t0 = time.perf_counter()
    test_logits = _kernel_predict(model, blocks, pooled if post_pool else None, np.asarray(split["test"]), device,
                                  int(best_candidate["hp"].get("batch_size", 128)))
    _sync(device)
    inference_seconds = time.perf_counter() - t0
    test_y = bundle.y[split["test"]].cpu().numpy()
    test_metric = metric_value(bundle.metric, test_y, test_logits.numpy())
    gpu_peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    return {
        "test_metric": test_metric,
        "val_metric": best_candidate["val_metric"],
        "best_epoch": best_candidate["best_epoch"],
        "epochs_ran": best_candidate.get("epochs_ran", len(best_candidate.get("history", []))),
        "best_hp": best_candidate["hp"],
        "history": best_candidate["history"],
        "candidates": candidates,
        "preprocess_seconds_sum": prep_sum,
        "cache_access_seconds": cache_seconds,
        "cache_hit": cache_hit,
        "train_seconds": best_candidate["train_seconds"],
        "inference_seconds": inference_seconds,
        "param_count": best_candidate["param_count"],
        "rss_delta_bytes": int(max(rss_after_prep, process.memory_info().rss) - rss0),
        "peak_rss_bytes": peak_rss_bytes(),
        "gpu_peak_bytes": gpu_peak,
        "feature_cache_bytes": int(cache_path.stat().st_size) if cache_path.exists() else 0,
        "num_graphs": len(bundle.records),
        "num_train_graphs": int(len(split["train"])),
        "num_val_graphs": int(len(split["val"])),
        "num_test_graphs": int(len(split["test"])),
        "path_counts": counts,
    }


def degree_histogram(data_list: Sequence[object], indices: Sequence[int]) -> torch.Tensor:
    max_degree = 0
    degrees = []
    for i in indices:
        d = data_list[int(i)]
        deg = torch.bincount(d.edge_index[1], minlength=d.num_nodes)
        degrees.append(deg)
        max_degree = max(max_degree, int(deg.max()) if deg.numel() else 0)
    hist = torch.zeros(max_degree + 1, dtype=torch.long)
    for deg in degrees:
        hist += torch.bincount(deg, minlength=max_degree + 1)
    return hist


def _make_gnn(kind: str, bundle: DatasetBundle, hp: Dict[str, object], split) -> nn.Module:
    in_dim = int(bundle.pyg_data[0].x.shape[1])
    hidden = int(hp.get("hidden", 128))
    layers = int(hp.get("layers", 4))
    dropout = float(hp.get("dropout", 0.2))
    if kind == "gin":
        return GINBaseline(in_dim, hidden, bundle.output_dim, layers, dropout)
    if kind == "pna":
        hist = degree_histogram(bundle.pyg_data, split["train"])
        return PNABaseline(in_dim, hidden, bundle.output_dim, hist, layers, dropout)
    if kind in {"gps", "graphgps"}:
        return GPSBaseline(in_dim, hidden, bundle.output_dim, layers, int(hp.get("heads", 4)), dropout)
    raise ValueError(kind)


class _SizeBucketSampler:
    """Batch sampler that groups graphs of similar size.

    Dense-attention comparators (GraphGPS) pad every mini-batch to its largest graph, so on datasets
    whose graphs range from tens to thousands of nodes random batching wastes most of the attention
    compute.  Graphs are sorted by node count once, cut into consecutive batches, and (for training)
    the *order of batches* is reshuffled every epoch with the torch RNG so seeds stay controlled.
    Model, optimiser, grid, epoch budget and validation selection are untouched.
    """

    def __init__(self, data_list, batch_size: int, shuffle: bool):
        order = sorted(range(len(data_list)), key=lambda i: int(data_list[i].num_nodes))
        self.batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
        self.shuffle = shuffle

    def __iter__(self):
        if self.shuffle:
            perm = torch.randperm(len(self.batches)).tolist()
            return iter([self.batches[i] for i in perm])
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


def _gnn_loader(bundle, indices, batch_size, shuffle, bucket_by_size: bool = False):
    from torch_geometric.loader import DataLoader
    data_list = pyg_subset(bundle, indices)
    if bucket_by_size:
        return DataLoader(data_list, batch_sampler=_SizeBucketSampler(data_list, batch_size, shuffle))
    return DataLoader(data_list, batch_size=batch_size, shuffle=shuffle)


def _gnn_eval(model, loader, bundle, device):
    model.eval(); ys = []; outs = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch)
            outs.append(out.detach().cpu())
            ys.append(batch.y.detach().cpu().reshape(out.shape[0], -1) if bundle.task_type != "multiclass" else batch.y.detach().cpu().view(-1))
    out = torch.cat(outs, 0)
    y = torch.cat(ys, 0)
    return metric_value(bundle.metric, y.numpy(), out.numpy()), out, y


def _gnn_train_candidate(bundle, split, kind, hp, device, seed, bucket_by_size: bool = False):
    set_seed(seed)
    model = _make_gnn(kind, bundle, hp, split).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(hp.get("lr", 1e-3)), weight_decay=float(hp.get("weight_decay", 1e-4)))
    epochs = int(hp.get("epochs", 300)); patience = int(hp.get("patience", 50)); bs = int(hp.get("batch_size", 64))
    train_loader = _gnn_loader(bundle, split["train"], bs, True, bucket_by_size)
    val_loader = _gnn_loader(bundle, split["val"], bs, False, bucket_by_size)
    best = -float("inf") if maximize_metric(bundle.metric) else float("inf")
    best_state = None; best_epoch = -1; no_improve = 0; history = []
    _sync(device)
    t0 = time.perf_counter()
    for epoch in range(epochs):
        model.train(); total_loss = 0.; count = 0
        for batch in train_loader:
            if int(batch.num_graphs) == 1 and len(split["train"]) > 1:
                continue  # trailing single-graph batch: BatchNorm in training mode needs >1 sample
            batch = batch.to(device); opt.zero_grad(set_to_none=True)
            out = model(batch)
            target = batch.y
            if bundle.task_type != "multiclass":
                target = target.reshape_as(out)
            loss = compute_loss(bundle.task_type, out, target)
            loss.backward(); opt.step()
            total_loss += float(loss.detach().cpu()) * batch.num_graphs; count += batch.num_graphs
        val_score, _, _ = _gnn_eval(model, val_loader, bundle, device)
        _sync(device)
        history.append({"epoch": epoch, "loss": total_loss/max(count,1), "val": val_score,
                        "elapsed_seconds": time.perf_counter()-t0})
        improved = val_score > best if maximize_metric(bundle.metric) else val_score < best
        if np.isfinite(val_score) and improved:
            best = val_score; best_state = copy.deepcopy(model.state_dict()); best_epoch = epoch; no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience: break
    _sync(device)
    train_seconds = time.perf_counter() - t0
    if best_state is not None: model.load_state_dict(best_state)
    return {"model": model, "val_metric": float(best), "best_epoch": best_epoch, "history": history,
            "train_seconds": train_seconds, "epochs_ran": len(history),
            "param_count": sum(p.numel() for p in model.parameters())}


def run_gnn_experiment(
    bundle, split, kind, grid, device, seed, cache_root: Optional[Path] = None,
    force_rebuild_posenc: bool = False, bucket_by_size: bool = False,
):
    process = psutil.Process(os.getpid()); rss0 = process.memory_info().rss
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    posenc_seconds = 0.0; posenc_hit = False; posenc_bytes = 0
    if kind in {"gps", "graphgps"}:
        lap_vals = grid.get("lap_pe_dim", [0]) if isinstance(grid, dict) else [0]
        lap_vals = lap_vals if isinstance(lap_vals, (list, tuple)) else [lap_vals]
        lap_unique = sorted(set(int(v) for v in lap_vals))
        if len(lap_unique) > 1:
            raise ValueError("GraphGPS lap_pe_dim must be fixed within one task; use separate jobs to sweep it.")
        if lap_unique and lap_unique[0] > 0:
            posenc_seconds, posenc_hit, posenc_bytes = add_cached_laplacian_pe(
                bundle, cache_root or Path("cache/posenc"), lap_unique[0], force_rebuild=force_rebuild_posenc
            )
    candidates = []; best = None
    for i, hp in enumerate(expand_grid(grid)):
        c = _gnn_train_candidate(bundle, split, kind, hp, device, seed + i*1009, bucket_by_size)
        candidates.append({k:v for k,v in c.items() if k != "model"} | {"hp": hp})
        if best is None or ((c["val_metric"] > best["val_metric"]) if maximize_metric(bundle.metric) else (c["val_metric"] < best["val_metric"])):
            best = c | {"hp": hp}
    test_loader = _gnn_loader(bundle, split["test"], int(best["hp"].get("batch_size",64)), False, bucket_by_size)
    _sync(device); t0=time.perf_counter(); test_metric, _, _ = _gnn_eval(best["model"], test_loader, bundle, device); _sync(device); infer=time.perf_counter()-t0
    return {
        "test_metric": test_metric, "val_metric": best["val_metric"], "best_epoch": best["best_epoch"],
        "epochs_ran": best.get("epochs_ran", len(best.get("history", []))),
        "best_hp": best["hp"], "history": best["history"], "candidates": candidates,
        "preprocess_seconds_sum": float(posenc_seconds), "cache_access_seconds": float(posenc_seconds), "cache_hit": bool(posenc_hit),
        "train_seconds": best["train_seconds"], "inference_seconds": infer, "param_count": best["param_count"],
        "rss_delta_bytes": int(process.memory_info().rss-rss0),
        "peak_rss_bytes": peak_rss_bytes(),
        "gpu_peak_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type=="cuda" else 0,
        "feature_cache_bytes": int(posenc_bytes),
        "size_bucketed_batches": bool(bucket_by_size),
        "num_graphs": len(bundle.records),
        "num_train_graphs": int(len(split["train"])),
        "num_val_graphs": int(len(split["val"])),
        "num_test_graphs": int(len(split["test"])),
    }
