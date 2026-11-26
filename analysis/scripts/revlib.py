"""Shared library for the revision follow-up analyses.

Everything here is additive: the campaign code under ``src/epkgkn`` is imported unchanged
and the campaign records under ``results/`` are never written to.

Master feature tensors
----------------------
For one dataset and one cutoff we store, per graph, the *unnormalized* full positional lift
``B[c, p]`` (channel c, packed path coordinate p) for two path rules:

* ``rep``  one backend-selected shortest path per ordered pair (python-igraph, as in the campaign);
* ``tie``  every shortest path, each weighted by 1/sigma(s,t), so that every ordered pair still
           contributes total weight one. This is relabeling invariant.

All experimental arms (raw, length-only, mean-repeat, channel subsets, shuffles) are deterministic
linear functions of ``B`` and are derived on the fly, so every arm shares one path computation.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from epkgkn.config import load_yaml, resolve_grid  # noqa: E402
from epkgkn.core import (  # noqa: E402
    FeatureSpec, GraphRecord, allocate_template_channels, enrich_node_features,
    hsp_igraph_path_matrices, load_feature_cache, pad_feature_collection, to_networkx,
)
from epkgkn.data import get_split, load_dataset  # noqa: E402
from epkgkn import training as T  # noqa: E402
from epkgkn.runner import _feature_spec  # noqa: E402

STORE = ROOT / "analysis" / "store"
RECORDS = ROOT / "analysis" / "records"

# Headline configurations, read from the campaign suite files (never retyped).
HEADLINE = {
    "REDDIT-BINARY": dict(suite="tu_main", folds=10, campaign_seeds=[0], followup_seeds=[0, 1, 2]),
    "ZINC": dict(suite="modern_main", folds=1, campaign_seeds=[0, 1, 2, 3, 4], followup_seeds=[0, 1, 2, 3, 4]),
}
# The other eleven TU datasets of the main suite (path-rule extension study).
TU_OTHER = ["MUTAG", "PTC_MR", "BZR", "ENZYMES", "IMDB-BINARY", "IMDB-MULTI", "PROTEINS", "NCI1", "REDDIT-MULTI-5K", "COLLAB", "DD"]
FULL_STRUCT = ("degree", "core", "clustering")


def _suite_of(dataset: str) -> str:
    return HEADLINE[dataset]["suite"] if dataset in HEADLINE else "tu_main"


def suite_job(dataset: str, model: str) -> Tuple[dict, dict]:
    cfg = load_yaml(ROOT / "configs" / "suites" / f"{_suite_of(dataset)}.yaml")
    job = next(j for j in cfg["jobs"] if j["name"] == model)
    return cfg, job


def headline_grid(dataset: str) -> Dict[str, list]:
    _, job = suite_job(dataset, "EPK-GKN")
    return resolve_grid(job["grid"], dataset, ROOT)


def headline_spec(dataset: str, model: str, seed: int = 0) -> FeatureSpec:
    _, job = suite_job(dataset, model)
    return _feature_spec(job, dataset, seed, ROOT, {})


# --------------------------------------------------------------------------------------
# Path-position matrices
# --------------------------------------------------------------------------------------
def pack_index(cutoff: int) -> List[Tuple[int, int]]:
    """Packed coordinate order: r = 1..cutoff, position j = 0..r-1."""
    return [(r, j) for r in range(1, cutoff + 1) for j in range(r)]


def block_slices(cutoff: int) -> Dict[int, slice]:
    out, start = {}, 0
    for r in range(1, cutoff + 1):
        out[r] = slice(start, start + r)
        start += r
    return out


def geodesic_matrices(n: int, edges: Sequence[Tuple[int, int]], cutoff: int, weight: str = "tie"):
    """Position-count matrices over *all* shortest paths.

    weight='all': every geodesic counts one (the convention of the exact analysis).
    weight='tie': a geodesic from s to t counts 1/sigma(s,t) (tie-averaged).

    Returns (M, counts, tie_pairs, pairs) where M[r] is an n x r float64 array,
    counts[r] is the number of ordered pairs at distance r-1 (for 'tie') or the number of
    geodesics (for 'all'), tie_pairs is the number of ordered pairs s != t within the cutoff
    that have more than one shortest path, and pairs the number of such ordered pairs.

    Method: for a source s and target depth L, the dependency
        delta_L(s, v) = sum_{t: d(s,t)=L} w(s,t) sigma(s,v) sigma(v,t)
    obeys the Brandes-type recursion delta_L(s,v) = sigma(s,v) * sum_{w in succ(v)} delta_L(s,w)/sigma(s,w)
    with delta_L(s,t) = w(s,t) sigma(s,t) at depth L, and v occupies position d(s,v).
    """
    lmax = cutoff - 1
    slices = {r: np.zeros((n, r), dtype=np.float64) for r in range(1, cutoff + 1)}
    counts = {r: 0.0 for r in range(1, cutoff + 1)}
    if n == 0:
        return slices, counts, 0, 0
    if edges:
        e = np.asarray(edges, dtype=np.int64)
        a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
        a = ((a + a.T) > 0).astype(np.float64).tocsr()
    else:
        a = sp.csr_matrix((n, n), dtype=np.float64)
    # Level-synchronous BFS from every source: D[s, v], Sigma[s, v].
    dist = np.full((n, n), -1, dtype=np.int32)
    sigma = np.zeros((n, n), dtype=np.float64)
    idx = np.arange(n)
    dist[idx, idx] = 0
    sigma[idx, idx] = 1.0
    frontier = np.zeros((n, n), dtype=np.float64)
    frontier[idx, idx] = 1.0
    for lev in range(1, lmax + 1):
        nxt = (a @ frontier.T).T  # nxt[s, v] = sum_u frontier[s, u] A[u, v]
        new = (nxt > 0) & (dist < 0)
        if not new.any():
            break
        dist[new] = lev
        frontier = np.where(new, nxt, 0.0)
        sigma += frontier
    reach = dist >= 0
    off = reach & (dist > 0)
    pairs = int(off.sum())
    tie_pairs = int((off & (sigma > 1.5)).sum())
    inv_sigma = np.zeros_like(sigma)
    inv_sigma[reach] = 1.0 / sigma[reach]
    max_seen = int(dist.max())
    for L in range(0, max_seen + 1):
        r = L + 1
        at_l = dist == L
        if weight == "tie":
            delta = at_l.astype(np.float64)
            counts[r] = float(at_l.sum())
        else:
            delta = np.where(at_l, sigma, 0.0)
            counts[r] = float(delta.sum())
        for lev in range(L, 0, -1):
            src = np.where(dist == lev, delta * inv_sigma, 0.0)
            push = (a @ src.T).T
            delta += np.where(dist == lev - 1, push * sigma, 0.0)
        m = slices[r]
        for j in range(0, L + 1):
            m[:, j] = np.where(dist == j, delta, 0.0).sum(axis=0)
    return slices, counts, tie_pairs, pairs


def _pack(mats: Dict[int, np.ndarray], lift: np.ndarray, cutoff: int) -> np.ndarray:
    """B[c, p] = (F^T M_r)[c, j] in packed coordinates, float64."""
    cols = [lift.T @ np.asarray(mats[r], dtype=np.float64) for r in range(1, cutoff + 1)]
    return np.concatenate(cols, axis=1)


def master_for_record(args):
    rec_edges, x, n, cutoff, want_tie = args
    record = GraphRecord(edge_index=rec_edges, x=x, y=torch.zeros(1), graph_id="", num_nodes=n)
    g = to_networkx(record)
    spec = FeatureSpec(k=2, structural=FULL_STRUCT, cutoff=cutoff)
    t0 = time.perf_counter()
    lift = enrich_node_features(x.float(), g, spec).double().numpy()  # same float32 lift as the campaign
    t_lift = time.perf_counter() - t0
    t0 = time.perf_counter()
    mats, counts = hsp_igraph_path_matrices(g, cutoff)
    t_rep = time.perf_counter() - t0
    out = {
        "rep": _pack({r: m.numpy() for r, m in mats.items()}, lift, cutoff),
        "counts": np.asarray([counts.get(r, 0) for r in range(1, cutoff + 1)], dtype=np.int64),
        "pooled": lift.mean(axis=0) if n else np.zeros(lift.shape[1]),
        "n": n, "m": g.number_of_edges(), "t_lift": t_lift, "t_rep": t_rep,
    }
    if want_tie:
        t0 = time.perf_counter()
        tm, tcounts, tie_pairs, pairs = geodesic_matrices(n, list(g.edges()), cutoff, "tie")
        out["tie"] = _pack(tm, lift, cutoff)
        out["t_tie"] = time.perf_counter() - t0
        out["tie_pairs"], out["pairs"] = tie_pairs, pairs
        assert np.allclose([tcounts[r] for r in range(1, cutoff + 1)], out["counts"]), "pair counts differ"
    return out


def master_path(dataset: str, cutoff: int) -> Path:
    return STORE / "master" / f"{dataset}_cut{cutoff}.pt"


def build_master(dataset: str, cutoff: int, workers: int = 32, want_tie: bool = True, force: bool = False):
    path = master_path(dataset, cutoff)
    if path.exists() and not force:
        return torch.load(path)
    import multiprocessing as mp
    bundle = load_dataset(dataset, ROOT / "data")
    jobs = [(r.edge_index, r.x, r.n(), cutoff, want_tie) for r in bundle.records]
    order = np.argsort([-j[2] for j in jobs])  # largest graphs first for balanced scheduling
    t0 = time.perf_counter()
    with mp.get_context("fork").Pool(workers) as pool:
        res_sorted = pool.map(master_for_record, [jobs[i] for i in order], chunksize=1)
    res = [None] * len(jobs)
    for i, r in zip(order, res_sorted):
        res[i] = r
    # Lengths beyond the longest path of the collection carry only zero blocks; drop them (no template
    # is ever allocated there and zero blocks do not affect graph normalization).
    tot = np.stack([r["counts"] for r in res]).sum(axis=0)
    support = int(np.max(np.nonzero(tot)[0]) + 1) if tot.any() else 1
    keep = support * (support + 1) // 2
    for r in res:
        r["rep"] = r["rep"][:, :keep]; r["counts"] = r["counts"][:support]
        if want_tie:
            r["tie"] = r["tie"][:, :keep]
    config_cutoff, cutoff = cutoff, support
    payload = {
        "dataset": dataset, "cutoff": cutoff, "config_cutoff": config_cutoff, "wall_seconds": time.perf_counter() - t0, "workers": workers,
        "rep": torch.from_numpy(np.stack([r["rep"] for r in res])),
        "counts": torch.from_numpy(np.stack([r["counts"] for r in res])),
        "pooled": torch.from_numpy(np.stack([r["pooled"] for r in res])),
        "n": torch.tensor([r["n"] for r in res]), "m": torch.tensor([r["m"] for r in res]),
        "t_lift": torch.tensor([r["t_lift"] for r in res]), "t_rep": torch.tensor([r["t_rep"] for r in res]),
        "x_dim": int(bundle.records[0].x.shape[1]),
    }
    if want_tie:
        payload["tie"] = torch.from_numpy(np.stack([r["tie"] for r in res]))
        payload["t_tie"] = torch.tensor([r["t_tie"] for r in res])
        payload["tie_pairs"] = torch.tensor([r["tie_pairs"] for r in res])
        payload["pairs"] = torch.tensor([r["pairs"] for r in res])
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return payload


# --------------------------------------------------------------------------------------
# Arms: deterministic functions of the master tensor
# --------------------------------------------------------------------------------------
def channel_index(x_dim: int, which: str) -> List[int]:
    d = x_dim
    raw = list(range(0, d))
    prop = list(range(d, 3 * d))
    struct = list(range(3 * d, 3 * d + 3))
    return {"raw": raw, "full": raw + prop + struct, "prop": raw + prop, "struct": raw + struct}[which]


ARMS = {
    # name: (channels, pooling, uses the pooled global vector)
    "raw": ("raw", "pos", False),
    "raw_gpool": ("raw", "pos", True),
    "full_len": ("full", "len", False),
    "full_len_pm": ("full", "len", False),
    "full_meanrep": ("full", "meanrep", False),
    # raw blocks untouched; only the added (propagated and structural) channels lose their positional variation
    "full_addmean": ("full", "addmean", False),
    "full_pos": ("full", "pos", False),
    "prop_pos": ("prop", "pos", False),
    "struct_pos": ("struct", "pos", False),
    "full_shuf_graph": ("full", "shuf_graph", False),
    "full_shuf_shared": ("full", "shuf_shared", False),
}


def make_arm(master: dict, arm: str, path_rule: str = "rep", normalize: bool = True, graph_ids: Optional[Sequence[str]] = None):
    """Return (blocks {r: [G, D_r] float32}, pooled [G, q] float32 or None, use_post_pool)."""
    channels, pooling, use_pool = ARMS[arm]
    cutoff = int(master["cutoff"])
    b = master[path_rule][:, channel_index(master["x_dim"], channels), :].clone()  # [G, c, P] float64
    sl = block_slices(cutoff)
    g = b.shape[0]
    blocks: Dict[int, torch.Tensor] = {}
    if pooling == "shuf_shared":
        rng = np.random.default_rng(int(hashlib.sha1(b"shared-position-permutation").hexdigest()[:8], 16))
        shared = {r: torch.as_tensor(rng.permutation(r)) for r in range(1, cutoff + 1)}
    for r in range(1, cutoff + 1):
        br = b[:, :, sl[r]]  # [G, c, r]
        if pooling == "len":
            br = br.sum(dim=2, keepdim=True)
        elif pooling == "meanrep":
            br = br.mean(dim=2, keepdim=True).expand(-1, -1, r)
        elif pooling == "addmean":
            xd = int(master["x_dim"])
            br = br.clone()
            br[:, xd:, :] = br[:, xd:, :].mean(dim=2, keepdim=True).expand(-1, -1, r)
        elif pooling == "shuf_shared" and r > 1:
            br = br[:, :, shared[r]]
        elif pooling == "shuf_graph" and r > 1:
            br = br.clone()
            for i in range(g):
                gid = graph_ids[i] if graph_ids is not None else str(i)
                rng = np.random.default_rng(int(hashlib.sha1(f"shuffle:{gid}:{r}".encode()).hexdigest()[:8], 16))
                br[i] = br[i][:, torch.as_tensor(rng.permutation(r))]
        blocks[r] = br.permute(0, 2, 1).reshape(g, -1)  # position-major, as in the campaign
    if normalize:
        flat = torch.cat([blocks[r] for r in sorted(blocks)], dim=1)
        nrm = torch.linalg.vector_norm(flat, dim=1, keepdim=True)
        nrm = torch.where(nrm > 0, nrm, torch.ones_like(nrm))
        blocks = {r: v / nrm for r, v in blocks.items()}
    pooled = None
    if use_pool:
        pooled = master["pooled"].clone()
        if normalize:
            pn = torch.linalg.vector_norm(pooled, dim=1, keepdim=True)
            pooled = pooled / torch.where(pn > 0, pn, torch.ones_like(pn))
        pooled = pooled.float()
    return {r: v.float() for r, v in blocks.items()}, pooled, use_pool


def campaign_cache(dataset: str, model: str):
    """Load the campaign's own cached features for a headline model (original float32 vectors)."""
    spec = headline_spec(dataset, model)
    path = ROOT / "cache" / "features" / dataset / f"features_{spec.cache_key()}.pt"
    feats = load_feature_cache(path)
    blocks, pooled, counts = pad_feature_collection(feats)
    per_graph = np.asarray([[f.path_counts.get(r, 0) for r in range(1, spec.cutoff + 1)] for f in feats], dtype=np.int64)
    return blocks, pooled, counts, per_graph, spec, path


# --------------------------------------------------------------------------------------
# Training wrapper around the unchanged campaign trainer
# --------------------------------------------------------------------------------------
def counts_for(per_graph_counts: np.ndarray, idx: Optional[np.ndarray]) -> Dict[int, int]:
    c = per_graph_counts if idx is None else per_graph_counts[np.asarray(idx, dtype=int)]
    tot = c.sum(axis=0)
    return {r + 1: int(tot[r]) for r in range(len(tot))}


def param_count_for(blocks, channels, output_dim, pooled_dim=0, pooled_projection=0) -> int:
    from epkgkn.models import HierarchicalTemplateNet
    block_dims = {r: int(x.shape[1]) for r, x in blocks.items() if r in channels}
    tot = sum(channels.values())
    m = HierarchicalTemplateNet(block_dims, channels, output_dim, hidden_dims=(max(64, tot // 2), max(32, tot // 4)),
                                pooled_dim=pooled_dim, pooled_projection=pooled_projection)
    return sum(p.numel() for p in m.parameters())


def matched_hidden(blocks, counts, output_dim, target_params: int, h0: int) -> int:
    """Template budget H whose realized parameter count is closest to target (no labels involved)."""
    best, best_gap = h0, None
    for h in range(max(16, h0 // 2), 4 * h0 + 1):
        ch = allocate_template_channels(counts, h)
        gap = abs(param_count_for(blocks, ch, output_dim) - target_params)
        if best_gap is None or gap < best_gap:
            best, best_gap = h, gap
    return best


def run_arm(bundle, blocks, pooled, counts, split, grid, use_post_pool, device, seed, save_prefix: Optional[Path] = None):
    """Grid search with validation selection, exactly as epkgkn.training.run_kernel_experiment,
    but returns/saves the selected checkpoint and its predictions."""
    if pooled is None:
        pooled = torch.zeros((len(bundle.records), 0))
    candidates, best = [], None
    for i, hp in enumerate(T.expand_grid(grid)):
        cand = T._kernel_train_candidate(bundle, blocks, pooled, counts, split, hp, use_post_pool, device, seed + i * 1009)
        candidates.append({"hp": hp, "val_metric": cand["val_metric"], "best_epoch": cand["best_epoch"],
                           "epochs_ran": cand["epochs_ran"], "param_count": cand["param_count"],
                           "channels": cand["channels"], "train_seconds": cand["train_seconds"],
                           "history_head": cand["history"][:3]})
        if best is None:
            best = cand | {"hp": hp, "index": i}
        else:
            better = cand["val_metric"] > best["val_metric"] if T.maximize_metric(bundle.metric) else cand["val_metric"] < best["val_metric"]
            if better:
                best = cand | {"hp": hp, "index": i}
    model = best["model"]
    bs = int(best["hp"].get("batch_size", 128))
    pp = pooled if use_post_pool else None
    preds = {k: T._kernel_predict(model, blocks, pp, np.asarray(split[k]), device, bs).numpy() for k in ("val", "test")}
    y = bundle.y.cpu().numpy()
    out = {
        "test_metric": T.metric_value(bundle.metric, y[split["test"]], preds["test"]),
        "val_metric": best["val_metric"], "best_epoch": best["best_epoch"], "epochs_ran": best["epochs_ran"],
        "best_hp": best["hp"], "selected_candidate": best["index"], "param_count": best["param_count"],
        "channels": best["channels"], "train_seconds": best["train_seconds"],
        "history": best["history"], "candidates": candidates,
        "n_train": int(len(split["train"])), "n_val": int(len(split["val"])), "n_test": int(len(split["test"])),
    }
    if save_prefix is not None:
        save_prefix.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "channels": best["channels"], "block_dims": {r: int(x.shape[1]) for r, x in blocks.items() if r in best["channels"]},
                    "hp": best["hp"], "output_dim": bundle.output_dim, "use_post_pool": use_post_pool,
                    "pooled_dim": int(pooled.shape[1]) if use_post_pool else 0}, str(save_prefix) + ".ckpt.pt")
        np.savez_compressed(str(save_prefix) + ".pred.npz", test_idx=np.asarray(split["test"]), val_idx=np.asarray(split["val"]),
                            test_pred=preds["test"], val_pred=preds["val"])
    return out, model


def load_checkpoint(prefix: Path, device="cpu"):
    from epkgkn.models import HierarchicalTemplateNet
    ck = torch.load(str(prefix) + ".ckpt.pt", map_location="cpu")
    ch = {int(k): int(v) for k, v in ck["channels"].items()}
    bd = {int(k): int(v) for k, v in ck["block_dims"].items()}
    tot = sum(ch.values())
    hp = ck["hp"]
    model = HierarchicalTemplateNet(
        bd, ch, ck["output_dim"], hidden_dims=(int(hp.get("hidden1", max(64, tot // 2))), int(hp.get("hidden2", max(32, tot // 4)))),
        dropout=float(hp.get("dropout", 0.2)), norm=str(hp.get("norm", "batch_norm")), pooled_dim=ck["pooled_dim"],
        pooled_projection=int(hp.get("pooled_projection", 64 if ck["use_post_pool"] else 0)))
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck


def split_hash(split: Dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in ("train", "val", "test"):
        h.update(np.asarray(split[k], dtype=np.int64).tobytes())
    return h.hexdigest()[:16]


def corrected_t_interval(d: Sequence[float], k_folds: int = 10):
    """Nadeau-Bengio-style interval used throughout the paper (approximate)."""
    from scipy.stats import t as student_t
    x = np.asarray(d, dtype=float)
    n = len(x)
    mean, s = float(x.mean()), float(x.std(ddof=1))
    se = float(np.sqrt((1.0 / n + 1.0 / (k_folds - 1)) * s * s))
    crit = float(student_t.ppf(0.975, n - 1))
    p = float(2 * student_t.sf(abs(mean / se), n - 1)) if se > 0 else (0.0 if mean else 1.0)
    return mean, mean - crit * se, mean + crit * se, p


def seed_bootstrap_interval(d: Sequence[float], n_boot: int = 10000, seed: int = 0):
    """Percentile bootstrap over paired seed differences, identical to scripts/aggregate.py."""
    x = np.asarray(d, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for i in range(n_boot):
        means[i] = rng.choice(x, size=len(x), replace=True).mean()
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(x.mean()), float(lo), float(hi)
