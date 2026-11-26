from __future__ import annotations

import hashlib
import json
import math
import os
import time
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class GraphRecord:
    """Minimal graph container independent of PyG/DGL.

    edge_index is [2, E] with undirected edges allowed in one or both directions.
    x is [N, D]. y may be scalar or vector.
    """

    edge_index: torch.Tensor
    x: torch.Tensor
    y: torch.Tensor
    graph_id: str
    num_nodes: Optional[int] = None

    def n(self) -> int:
        return int(self.num_nodes if self.num_nodes is not None else self.x.shape[0])


@dataclass
class FeatureSpec:
    k: int = 2
    structural: Tuple[str, ...] = ("degree", "core", "clustering")
    square_channels: bool = False
    cutoff: Optional[int] = 10  # path block length r, not edge distance
    path_mode: str = "hsp_igraph"  # hsp_igraph | representative | all_geodesic
    normalize_graph: bool = True
    placement: str = "inside_path"  # inside_path | raw | post_pool | length_only | position_shuffle
    feature_noise_std: float = 0.0
    edge_drop_prob: float = 0.0
    evidence_mode: str = "full"  # full | constant | degree | mask
    evidence_keep_prob: float = 1.0
    seed: int = 0

    def cache_key(self) -> str:
        payload_dict = asdict(self)
        # Training seed should not duplicate deterministic feature caches. Keep it only for
        # interventions that actually use randomness.
        stochastic = (
            self.placement == "position_shuffle" or self.feature_noise_std > 0 or
            self.edge_drop_prob > 0 or self.evidence_mode == "mask"
        )
        if not stochastic:
            payload_dict["seed"] = 0
        payload = json.dumps(payload_dict, sort_keys=True)
        return hashlib.sha1(payload.encode()).hexdigest()[:16]


@dataclass
class GraphFeatures:
    blocks: Dict[int, torch.Tensor]
    pooled_enriched: torch.Tensor
    path_counts: Dict[int, int]
    denr: int
    preprocessing_seconds: float
    metadata: Dict[str, object]

    def flatten(self) -> torch.Tensor:
        if not self.blocks:
            return torch.zeros(0, dtype=torch.float32)
        return torch.cat([self.blocks[r].reshape(-1) for r in sorted(self.blocks)], dim=0)


def _undirected_edges(edge_index: torch.Tensor, n: int) -> List[Tuple[int, int]]:
    if edge_index.numel() == 0:
        return []
    ei = edge_index.detach().cpu().long().numpy()
    seen = set()
    out = []
    for u, v in zip(ei[0], ei[1]):
        u, v = int(u), int(v)
        if u == v or not (0 <= u < n and 0 <= v < n):
            continue
        a, b = (u, v) if u < v else (v, u)
        if (a, b) not in seen:
            seen.add((a, b))
            out.append((a, b))
    out.sort()
    return out


def to_networkx(record: GraphRecord) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(range(record.n()))
    g.add_edges_from(_undirected_edges(record.edge_index, record.n()))
    return g


def apply_evidence_intervention(x: torch.Tensor, g: nx.Graph, spec: FeatureSpec, graph_id: str) -> torch.Tensor:
    x = x.detach().cpu().float().clone()
    n = x.shape[0]
    if x.ndim == 1:
        x = x[:, None]
    mode = spec.evidence_mode
    if mode == "constant":
        x = torch.ones((n, 1), dtype=torch.float32)
    elif mode == "degree":
        deg = torch.tensor([g.degree(i) for i in range(n)], dtype=torch.float32)[:, None]
        mx = float(deg.max()) if deg.numel() else 1.0
        x = deg / max(mx, 1.0)
    elif mode == "mask":
        # Deterministic node-feature masking, matched across models via graph_id + seed.
        h = int(hashlib.sha1(f"{graph_id}:{spec.seed}".encode()).hexdigest()[:8], 16)
        gen = torch.Generator().manual_seed(h)
        keep = torch.rand(x.shape, generator=gen) < float(spec.evidence_keep_prob)
        x = x * keep.float()
    elif mode != "full":
        raise ValueError(f"Unknown evidence_mode={mode}")

    if spec.feature_noise_std > 0:
        h = int(hashlib.sha1(f"noise:{graph_id}:{spec.seed}".encode()).hexdigest()[:8], 16)
        gen = torch.Generator().manual_seed(h)
        x = x + torch.randn(x.shape, generator=gen) * float(spec.feature_noise_std)
    return x


def maybe_drop_edges(g: nx.Graph, spec: FeatureSpec, graph_id: str) -> nx.Graph:
    p = float(spec.edge_drop_prob)
    if p <= 0:
        return g
    h = int(hashlib.sha1(f"edge:{graph_id}:{spec.seed}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(h)
    hgraph = nx.Graph()
    hgraph.add_nodes_from(g.nodes())
    for e in sorted(g.edges()):
        if rng.random() >= p:
            hgraph.add_edge(*e)
    return hgraph


def normalized_adjacency(g: nx.Graph, dtype=torch.float32) -> torch.Tensor:
    n = g.number_of_nodes()
    rows: List[int] = []
    cols: List[int] = []
    for u, v in g.edges():
        rows.extend([u, v])
        cols.extend([v, u])
    rows.extend(range(n))
    cols.extend(range(n))
    idx = torch.tensor([rows, cols], dtype=torch.long)
    vals = torch.ones(len(rows), dtype=dtype)
    deg = torch.zeros(n, dtype=dtype)
    deg.index_add_(0, idx[0], vals)
    inv = deg.clamp_min(1).pow(-0.5)
    vals = inv[idx[0]] * vals * inv[idx[1]]
    return torch.sparse_coo_tensor(idx, vals, (n, n)).coalesce()


def structural_channels(g: nx.Graph, names: Sequence[str]) -> torch.Tensor:
    n = g.number_of_nodes()
    cols: List[torch.Tensor] = []
    for name in names:
        if name == "degree":
            v = torch.tensor([g.degree(i) for i in range(n)], dtype=torch.float32)
            v = v / max(float(v.max()) if v.numel() else 0.0, 1.0)
        elif name == "core":
            if g.number_of_edges() == 0:
                vals = {i: 0 for i in range(n)}
            else:
                vals = nx.core_number(g)
            v = torch.tensor([vals.get(i, 0) for i in range(n)], dtype=torch.float32)
            v = v / max(float(v.max()) if v.numel() else 0.0, 1.0)
        elif name == "clustering":
            vals = nx.clustering(g)
            v = torch.tensor([vals.get(i, 0.0) for i in range(n)], dtype=torch.float32)
        else:
            raise ValueError(f"Unknown structural channel {name}")
        cols.append(v[:, None])
    return torch.cat(cols, dim=1) if cols else torch.zeros((n, 0), dtype=torch.float32)


def enrich_node_features(x: torch.Tensor, g: nx.Graph, spec: FeatureSpec) -> torch.Tensor:
    """X_enr = [X, Ahat X, ..., Ahat^K X, S(G), optional squares]."""
    x = x.float()
    blocks = [x]
    if spec.k > 0:
        ahat = normalized_adjacency(g)
        cur = x
        for _ in range(spec.k):
            cur = torch.sparse.mm(ahat, cur)
            blocks.append(cur)
    if spec.structural:
        blocks.append(structural_channels(g, spec.structural))
    base = torch.cat(blocks, dim=1)
    if spec.square_channels:
        # Diagnostic second-moment channel: coordinate-wise square of non-structural+structural lift.
        base = torch.cat([base, base.square()], dim=1)
    return base


def _accumulate_paths(n: int, paths_by_r: Dict[int, List[Sequence[int]]], acc: Dict[int, np.ndarray], counts: Dict[int, int]) -> None:
    """Vectorised position-count accumulation shared by the representative-path builders.

    Exactly equivalent to ``for path: for j, v in enumerate(path): mats[r][v, j] += 1`` but uses one
    integer ``bincount`` per (source, length) instead of one scalar tensor update per path node.
    Counts are accumulated as int64 and only cast to float32 at the end, so results are exact.
    """
    for r, plist in paths_by_r.items():
        arr = np.asarray(plist, dtype=np.int64)  # [P, r]
        flat = arr.ravel() * r + np.tile(np.arange(r, dtype=np.int64), arr.shape[0])
        bc = np.bincount(flat, minlength=n * r).reshape(n, r)
        if r not in acc:
            acc[r] = np.zeros((n, r), dtype=np.int64)
            counts[r] = 0
        acc[r] += bc
        counts[r] += int(arr.shape[0])


def _finalize_path_matrices(n: int, acc: Dict[int, np.ndarray], counts: Dict[int, int], cutoff: Optional[int]) -> Tuple[Dict[int, torch.Tensor], Dict[int, int]]:
    # Fill missing hierarchy blocks between 1 and largest observed/cutoff, matching fixed-coordinate use.
    upper = cutoff if cutoff is not None else (max(acc) if acc else 1)
    mats: Dict[int, torch.Tensor] = {}
    for r in range(1, upper + 1):
        if r in acc:
            mats[r] = torch.from_numpy(acc[r].astype(np.float32))
        else:
            mats[r] = torch.zeros((n, r), dtype=torch.float32)
        counts.setdefault(r, 0)
    return dict(sorted(mats.items())), dict(sorted(counts.items()))


def representative_path_matrices(g: nx.Graph, cutoff: Optional[int]) -> Tuple[Dict[int, torch.Tensor], Dict[int, int]]:
    """One deterministic shortest path per ordered source-target pair.

    This intentionally mirrors the scalable representative-path convention used by HSP-GKN-like
    code: BFS neighbors are sorted, so ties are deterministic for a fixed node labeling.
    """
    n = g.number_of_nodes()
    acc: Dict[int, np.ndarray] = {}
    counts: Dict[int, int] = {}
    max_r = cutoff if cutoff is not None else n

    adj = [sorted(g.neighbors(i)) for i in range(n)]
    from collections import deque
    for s in range(n):
        parent = [-1] * n
        dist = [-1] * n
        dist[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            if dist[u] + 1 >= max_r:
                continue
            for v in adj[u]:
                if dist[v] == -1:
                    dist[v] = dist[u] + 1
                    parent[v] = u
                    q.append(v)
        by_r: Dict[int, List[Sequence[int]]] = {}
        for t in range(n):
            if dist[t] < 0:
                continue
            r = dist[t] + 1
            if cutoff is not None and r > cutoff:
                continue
            path = [t]
            cur = t
            while cur != s:
                cur = parent[cur]
                if cur < 0:
                    path = []
                    break
                path.append(cur)
            if not path:
                continue
            path.reverse()
            by_r.setdefault(r, []).append(path)
        _accumulate_paths(n, by_r, acc, counts)

    return _finalize_path_matrices(n, acc, counts, cutoff)


def all_geodesic_path_matrices(g: nx.Graph, cutoff: Optional[int]) -> Tuple[Dict[int, torch.Tensor], Dict[int, int]]:
    """Count every shortest path without enumerating path objects.

    For undirected unweighted graphs, precompute distance and shortest-path-count matrices.
    For ordered (s,t), a node v is at position j on a shortest path iff
    d(s,v)=j, d(v,t)=d(s,t)-j. The number of such geodesics through v is
    sigma(s,v)*sigma(v,t). This yields relabeling-invariant positional count matrices.

    Complexity is O(n(n+m) + n^3) in this straightforward implementation and is intended for
    invariance checks / small-to-medium graphs, not the main scalability path.
    """
    n = g.number_of_nodes()
    max_r = cutoff if cutoff is not None else n
    dmat = np.full((n, n), -1, dtype=np.int32)
    sigma = np.zeros((n, n), dtype=np.float64)
    adj = [list(g.neighbors(i)) for i in range(n)]
    from collections import deque
    for s in range(n):
        d = np.full(n, -1, dtype=np.int32)
        sig = np.zeros(n, dtype=np.float64)
        d[s] = 0
        sig[s] = 1.0
        q = deque([s])
        order = []
        while q:
            u = q.popleft()
            order.append(u)
            if d[u] + 1 >= max_r:
                continue
            for v in adj[u]:
                if d[v] < 0:
                    d[v] = d[u] + 1
                    q.append(v)
                if d[v] == d[u] + 1:
                    sig[v] += sig[u]
        dmat[s] = d
        sigma[s] = sig

    mats: Dict[int, torch.Tensor] = {}
    counts: Dict[int, int] = {}
    for s in range(n):
        for t in range(n):
            L = int(dmat[s, t])
            if L < 0:
                continue
            r = L + 1
            if cutoff is not None and r > cutoff:
                continue
            if r not in mats:
                mats[r] = torch.zeros((n, r), dtype=torch.float64)
                counts[r] = 0
            total_geodesics = int(round(sigma[s, t]))
            counts[r] += total_geodesics
            for v in range(n):
                j = int(dmat[s, v])
                if j < 0 or j > L:
                    continue
                if dmat[v, t] == L - j:
                    mats[r][v, j] += float(sigma[s, v] * sigma[v, t])

    upper = cutoff if cutoff is not None else (max(mats) if mats else 1)
    for r in range(1, upper + 1):
        mats.setdefault(r, torch.zeros((n, r), dtype=torch.float64))
        counts.setdefault(r, 0)
    return {r: m.float() for r, m in sorted(mats.items())}, dict(sorted(counts.items()))



def hsp_igraph_path_matrices(g: nx.Graph, cutoff: Optional[int]) -> Tuple[Dict[int, torch.Tensor], Dict[int, int]]:
    """HSP-GKN-compatible representative shortest-path count matrices.

    The public HSP-GKN implementation uses python-igraph ``get_shortest_paths`` and retains
    one shortest path per ordered source/target pair.  This routine mirrors that convention
    while keeping the count-matrix representation used by EPK-GKN.
    """
    try:
        import igraph as ig
    except Exception as e:
        raise ImportError(
            "path_mode='hsp_igraph' requires python-igraph. Install with ./bootstrap_env.sh"
        ) from e
    n = g.number_of_nodes()
    edges = [(int(u), int(v)) for u, v in g.edges()]
    gi = ig.Graph(n=n, edges=edges, directed=False)
    acc: Dict[int, np.ndarray] = {}
    counts: Dict[int, int] = {}
    targets = list(range(n))
    with warnings.catch_warnings():
        # igraph emits a RuntimeWarning for unreachable targets in disconnected graphs; those
        # targets simply yield empty paths, which are skipped below exactly as before.
        warnings.simplefilter("ignore", RuntimeWarning)
        for s in range(n):
            paths = gi.get_shortest_paths(s, to=targets, output="vpath", algorithm="dijkstra")
            by_r: Dict[int, List[Sequence[int]]] = {}
            for path in paths:
                r = len(path)
                if r == 0 or (cutoff is not None and r > cutoff):
                    continue
                by_r.setdefault(r, []).append(path)
            _accumulate_paths(n, by_r, acc, counts)
    return _finalize_path_matrices(n, acc, counts, cutoff)

def path_matrices(g: nx.Graph, spec: FeatureSpec):
    if spec.path_mode == "hsp_igraph":
        return hsp_igraph_path_matrices(g, spec.cutoff)
    if spec.path_mode == "representative":
        return representative_path_matrices(g, spec.cutoff)
    if spec.path_mode == "all_geodesic":
        return all_geodesic_path_matrices(g, spec.cutoff)
    raise ValueError(f"Unknown path_mode={spec.path_mode}")


def build_graph_features(record: GraphRecord, spec: FeatureSpec) -> GraphFeatures:
    t0 = time.perf_counter()
    g = to_networkx(record)
    g = maybe_drop_edges(g, spec, record.graph_id)
    x = apply_evidence_intervention(record.x, g, spec, record.graph_id)

    if spec.placement == "raw":
        x_enr = x
        x_path = x
    elif spec.placement == "post_pool":
        # Control: keep the shortest-path representation identical to HSP/raw,
        # but expose the same enriched evidence only after path-template matching.
        x_enr = enrich_node_features(x, g, spec)
        x_path = x
    else:
        x_enr = enrich_node_features(x, g, spec)
        x_path = x_enr

    mats, path_counts = path_matrices(g, spec)
    blocks: Dict[int, torch.Tensor] = {}
    rng_seed = int(hashlib.sha1(f"shuffle:{record.graph_id}:{spec.seed}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(rng_seed)

    for r, mr in mats.items():
        if spec.placement == "length_only":
            # Preserve length r but discard positional coordinate j.
            agg = mr.sum(dim=1, keepdim=True)
            block = (x_path.T @ agg).reshape(-1)
        else:
            block_matrix = x_path.T @ mr
            if spec.placement == "position_shuffle" and r > 1:
                perm = torch.tensor(rng.permutation(r), dtype=torch.long)
                block_matrix = block_matrix[:, perm]
            # HSP-GKN flattens position-major: [position, channel].
            block = block_matrix.T.contiguous().reshape(-1)
        blocks[r] = block.float()

    pooled = x_enr.mean(dim=0) if x_enr.shape[0] else torch.zeros(x_enr.shape[1])
    if spec.normalize_graph:
        flat_norm = torch.linalg.vector_norm(torch.cat([b for _, b in sorted(blocks.items())])) if blocks else torch.tensor(0.)
        if float(flat_norm) > 0:
            blocks = {r: b / flat_norm for r, b in blocks.items()}
        pn = torch.linalg.vector_norm(pooled)
        if float(pn) > 0:
            pooled = pooled / pn

    return GraphFeatures(
        blocks=blocks,
        pooled_enriched=pooled.float(),
        path_counts=path_counts,
        denr=int(x_enr.shape[1]),
        preprocessing_seconds=time.perf_counter() - t0,
        metadata={
            "n": g.number_of_nodes(),
            "m": g.number_of_edges(),
            "placement": spec.placement,
            "path_mode": spec.path_mode,
            "spec": asdict(spec),
        },
    )


def pad_feature_collection(features: Sequence[GraphFeatures]) -> Tuple[Dict[int, torch.Tensor], torch.Tensor, Dict[int, int]]:
    """Stack variable graph feature blocks into fixed per-r tensors.

    Each block is already fixed for a given r and denr; graphs missing the length have zero block.
    Returns blocks[r] = [G, D_r], pooled [G,D_pool], aggregate path_counts.
    """
    if not features:
        return {}, torch.zeros((0, 0)), {}
    all_r = sorted(set().union(*(f.blocks.keys() for f in features)))
    dims = {r: max((f.blocks[r].numel() for f in features if r in f.blocks), default=0) for r in all_r}
    stacked: Dict[int, torch.Tensor] = {}
    for r in all_r:
        rows = []
        for f in features:
            b = f.blocks.get(r, torch.zeros(dims[r]))
            if b.numel() < dims[r]:
                b = F.pad(b, (0, dims[r] - b.numel()))
            rows.append(b)
        stacked[r] = torch.stack(rows, dim=0)
    pdim = max(f.pooled_enriched.numel() for f in features)
    pooled = torch.stack([F.pad(f.pooled_enriched, (0, pdim - f.pooled_enriched.numel())) for f in features])
    counts: Dict[int, int] = {}
    for f in features:
        for r, c in f.path_counts.items():
            counts[r] = counts.get(r, 0) + int(c)
    return stacked, pooled, counts


def allocate_template_channels(path_counts: Dict[int, int], total_hidden: int, min_per_length: int = 5) -> Dict[int, int]:
    """HSP-GKN-style proportional hidden-template allocation with robust edge cases."""
    keys = sorted(k for k, v in path_counts.items() if v > 0)
    if not keys:
        return {1: max(min_per_length, total_hidden)}
    total_paths = sum(path_counts[k] for k in keys)
    # Mirrors official implementation's p ~= total_paths/hidden_paths, then ceil(v/p).
    p = max(1, int(total_paths / max(total_hidden, 1)))
    out = {k: max(int(math.ceil(path_counts[k] / p)), min_per_length) for k in keys}
    return out


def save_feature_cache(path: Path, features: Sequence[GraphFeatures]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = []
    for f in features:
        payload.append({
            "blocks": f.blocks,
            "pooled_enriched": f.pooled_enriched,
            "path_counts": f.path_counts,
            "denr": f.denr,
            "preprocessing_seconds": f.preprocessing_seconds,
            "metadata": f.metadata,
        })
    torch.save(payload, path)


def load_feature_cache(path: Path) -> List[GraphFeatures]:
    payload = torch.load(path, map_location="cpu")
    return [GraphFeatures(**d) for d in payload]
