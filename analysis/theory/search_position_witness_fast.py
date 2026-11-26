#!/usr/bin/env python3
"""Two-stage search for a length-to-position witness of the default lift on a large catalogue.

Stage 1 (floating point, batched): for every graph compute the length summary of the default lift
(constant-one evidence, no normalization) and bucket graphs whose summaries agree to 1e-7. Two
bucketings with offset rounding grids are used, so two graphs with equal summaries share a bucket in
at least one of them even if a coordinate lies on a rounding boundary.
Stage 2 (exact): every graph in a shared bucket is re-evaluated with exact.py, and pairs with equal
exact length summaries are compared on their exact positional blocks.

    python search_position_witness_fast.py data/graph10c.g6 --rules all,tie --workers 24
"""
from __future__ import annotations
import argparse, json, multiprocessing as mp, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import networkx as nx
import exact as X


def decode_g6(buf: bytes, n: int) -> np.ndarray:
    """Vectorized graph6 decoder for a file in which every graph has n vertices."""
    nb = (n * (n - 1) // 2 + 5) // 6
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(-1, nb + 2)  # N byte, data bytes, newline
    assert (arr[:, 0] == n + 63).all() and (arr[:, -1] == 10).all()
    data = arr[:, 1:1 + nb].astype(np.int16) - 63
    bits = ((data[:, :, None] >> np.arange(5, -1, -1)) & 1).reshape(len(arr), -1)[:, :n * (n - 1) // 2]
    adj = np.zeros((len(arr), n, n), dtype=np.float64)
    k = 0
    for j in range(1, n):          # graph6 order: (0,1),(0,2),(1,2),(0,3),...
        for i in range(j):
            adj[:, i, j] = adj[:, j, i] = bits[:, k]
            k += 1
    return adj


def lift_batch(a: np.ndarray) -> np.ndarray:
    b, n, _ = a.shape
    deg = a.sum(2)
    dinv = 1.0 / np.sqrt(deg + 1.0)
    ah = (a + np.eye(n)) * dinv[:, :, None] * dinv[:, None, :]
    p1 = ah.sum(2)
    p2 = np.einsum("bij,bj->bi", ah, p1)
    # core numbers by vectorized peeling
    core = np.zeros((b, n))
    alive = np.ones((b, n), dtype=bool)
    for k in range(1, n):
        while True:
            d = np.einsum("bij,bj->bi", a, alive.astype(np.float64)) * alive
            drop = alive & (d < k)
            if not drop.any():
                break
            alive &= ~drop
        core[alive] = k
    tri = np.einsum("bij,bjk,bki->bi", a, a, a) / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        clus = np.where(deg > 1, 2.0 * tri / (deg * (deg - 1.0)), 0.0)
    dn = deg / np.maximum(deg.max(1, keepdims=True), 1.0)
    cn = core / np.maximum(core.max(1, keepdims=True), 1.0)
    return np.stack([np.ones((b, n)), p1, p2, dn, cn, clus], axis=2)


def signatures_batch(a: np.ndarray, rule: str):
    """Returns (length summaries [B, n, 6], positional blocks as a list over (L, j) of [B, 6])."""
    b, n, _ = a.shape
    f = lift_batch(a)
    powers = [np.broadcast_to(np.eye(n), a.shape).copy()]
    dist = np.full(a.shape, -1, dtype=np.int16)
    dist[:, np.arange(n), np.arange(n)] = 0
    for L in range(1, n):
        powers.append(powers[-1] @ a)
        new = (powers[-1] > 0) & (dist < 0)
        dist[new] = L
    p = [np.where(dist == j, powers[j], 0.0) for j in range(n)]
    length = np.zeros((b, n, 6))
    pos = []
    for L in range(n):
        ind = (dist == L).astype(np.float64)
        if rule == "tie":
            with np.errstate(divide="ignore", invalid="ignore"):
                ind = np.where(dist == L, 1.0 / powers[L], 0.0)
        for j in range(L + 1):
            m = np.einsum("bsv,bvt,bst->bv", p[j], p[L - j], ind, optimize=True)
            blk = np.einsum("bv,bvc->bc", m, f)
            pos.append(blk)
            length[:, L] += blk
    return length, pos


def stage1(args):
    path, start, stop, n, rule = args
    reclen = (n * (n - 1) // 2 + 5) // 6 + 2
    with open(path, "rb") as fh:
        fh.seek(start * reclen)
        buf = fh.read((stop - start) * reclen)
    a = decode_g6(buf, n)
    length, _ = signatures_batch(a, rule)
    flat = length.reshape(len(a), -1)
    k1 = np.round(flat * 1e7).astype(np.int64)
    k2 = np.floor(flat * 1e7).astype(np.int64)
    return start, [x.tobytes() for x in k1], [x.tobytes() for x in k2]


def exact_pair_check(lines, cand, rule):
    sig = {}
    for i in cand:
        g = nx.from_graph6_bytes(lines[i])
        s = X.signatures(g, rule)
        sig[i] = (s["full_length"], s["full_position"])
    groups = defaultdict(list)
    for i, (fl, fp) in sig.items():
        groups[fl].append(i)
    wit, same = [], 0
    for idx in groups.values():
        for x in range(len(idx)):
            for y in range(x + 1, len(idx)):
                if sig[idx[x]][1] != sig[idx[y]][1]:
                    wit.append((idx[x], idx[y]))
                else:
                    same += 1
    return wit, same, sum(1 for v in groups.values() if len(v) > 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("g6"); ap.add_argument("--rules", default="all,tie")
    ap.add_argument("--workers", type=int, default=16); ap.add_argument("--chunk", type=int, default=20000)
    a = ap.parse_args()
    path = Path(a.g6).resolve()
    raw = path.read_bytes()
    n = raw[0] - 63
    reclen = (n * (n - 1) // 2 + 5) // 6 + 2
    total = len(raw) // reclen
    lines = [raw[i * reclen:(i + 1) * reclen - 1] for i in range(total)]
    out = {"catalogue": Path(a.g6).name, "graphs": total, "n": n}
    with mp.Pool(a.workers) as pool:
        for rule in a.rules.split(","):
            t0 = time.time()
            jobs = [(str(path), s, min(s + a.chunk, total), n, rule) for s in range(0, total, a.chunk)]
            b1, b2 = defaultdict(list), defaultdict(list)
            for start, k1, k2 in pool.imap_unordered(stage1, jobs):
                for off, (x, y) in enumerate(zip(k1, k2)):
                    b1[x].append(start + off); b2[y].append(start + off)
            cand = sorted({i for b in (b1, b2) for v in b.values() if len(v) > 1 for i in v})
            distinct_float = len(b1)
            del b1, b2
            t1 = time.time()
            wit, same_pairs, classes = exact_pair_check(lines, cand, rule)
            res = {"distinct_length_summaries_float": distinct_float, "graphs_in_shared_buckets": len(cand),
                   "exact_length_summary_collision_classes": classes, "exact_pairs_equal_in_length_and_position": same_pairs,
                   "full_lift_length_to_position_witness_pairs": len(wit),
                   "witnesses": [{"indices": [i, j], "g6": [lines[i].decode(), lines[j].decode()]} for i, j in wit[:20]],
                   "stage1_seconds": t1 - t0, "stage2_seconds": time.time() - t1}
            out[rule] = res
            print(rule, json.dumps({k: v for k, v in res.items() if k != "witnesses"}), flush=True)
    (Path(__file__).resolve().parent / f"position_witness_fast_{Path(a.g6).stem}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
