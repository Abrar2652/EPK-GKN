#!/usr/bin/env python3
"""End-to-end latency for a previously unseen raw graph, batch size 1, REDDIT-BINARY accuracy configuration.

    python profile_latency.py --model {HSP,EPK,GIN,GPS} --device cuda:0 [--passes 3]

For each of the 200 held-out graphs of fold 0, processed alone, the stages are timed separately:
  convert   record -> model input container (PyG Data + Batch for GIN/GPS; nothing for the kernel models)
  features  shortest paths and signal construction (HSP, EPK) or eight Laplacian eigenvectors (GPS); none for GIN
  transfer  host -> GPU
  forward   one forward pass in eval mode
No feature cache is read or written. Model construction/loading and dataset disk I/O are outside the timed region.
The model is warmed on ten graphs first. The accelerator is synchronized around transfer and forward. One CPU thread.
HSP and EPK use the retrained headline checkpoints (fold 0, seed 0); GIN and the GPS-style model are instantiated with
the main-suite architecture (4 layers, width 128, GPS: 4 heads, 8 eigenvectors); their weights do not affect latency.
Each graph is timed in `passes` passes; the per-graph median over passes is stored.
"""
from __future__ import annotations
import argparse, json, resource, time
from pathlib import Path
import numpy as np, torch
import revlib as L
from epkgkn.core import build_graph_features
from epkgkn.data import _laplacian_pe_for_graph
from epkgkn.models.gnn import GINBaseline, GPSBaseline

DS = "REDDIT-BINARY"
OUT = L.RECORDS / "profile"


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=["HSP", "EPK", "GIN", "GPS"])
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--passes", type=int, default=3); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(1)
    dev = torch.device(a.device)
    from torch_geometric.data import Data, Batch
    bundle = L.load_dataset(DS, L.ROOT / "data")
    split = L.get_split(bundle, fold=0, seed=0)
    test = [int(i) for i in split["test"]]
    if a.limit:
        test = test[:a.limit]
    in_dim = int(bundle.records[0].x.shape[1])
    if a.model in ("HSP", "EPK"):
        arm = "raw" if a.model == "HSP" else "full_pos"
        spec = L.headline_spec(DS, "HSP-GKN-reimpl" if a.model == "HSP" else "EPK-GKN")
        mdl, _ = L.load_checkpoint(L.STORE / "followup" / "checkpoints" / f"{DS}__campaign_cache__{arm}__rep__collection__f0_s0", dev)
    elif a.model == "GIN":
        mdl = GINBaseline(in_dim, 128, bundle.output_dim, 4, 0.1).to(dev).eval()
    else:
        mdl = GPSBaseline(in_dim + 8, 128, bundle.output_dim, 4, 4, 0.1).to(dev).eval()
    params = sum(p.numel() for p in mdl.parameters())

    def one(gi):
        r = bundle.records[gi]
        t0 = time.perf_counter()
        if a.model in ("HSP", "EPK"):
            t1 = t0
            f = build_graph_features(r, spec)
            t2 = time.perf_counter()
            sync(dev); t2b = time.perf_counter()
            x = {k: f.blocks[k][None, :].to(dev) for k in mdl.lengths}
            sync(dev); t3 = time.perf_counter()
        else:
            d = Data(x=r.x.float(), edge_index=r.edge_index, num_nodes=r.n())
            t1 = time.perf_counter()
            if a.model == "GPS":
                d.x = torch.cat([d.x, _laplacian_pe_for_graph(d, 8)], dim=1)
            t2 = time.perf_counter()
            b = Batch.from_data_list([d])
            tb = time.perf_counter() - t2  # batching counts as conversion
            sync(dev); t2b = time.perf_counter()
            x = b.to(dev)
            sync(dev); t3 = time.perf_counter()
        with torch.no_grad():
            mdl(x)
        sync(dev); t4 = time.perf_counter()
        conv = (t1 - t0) + (tb if a.model in ("GIN", "GPS") else 0.0)
        feat = t2 - t1
        return conv, feat, t3 - t2b, t4 - t3, conv + feat + (t3 - t2b) + (t4 - t3)

    for gi in test[:10]:
        one(gi)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    T = np.zeros((a.passes, len(test), 5))
    for p in range(a.passes):
        for j, gi in enumerate(test):
            T[p, j] = one(gi)
    med = np.median(T, axis=0)
    rows = [{"graph": gi, "nodes": bundle.records[gi].n(), "edges": int(bundle.records[gi].edge_index.shape[1] // 2),
             "convert": float(m[0]), "features": float(m[1]), "transfer": float(m[2]), "forward": float(m[3]), "total": float(m[4])}
            for gi, m in zip(test, med)]
    res = {"dataset": DS, "model": a.model, "fold": 0, "graphs": len(test), "passes": a.passes, "warmup_graphs": 10, "batch_size": 1,
           "threads": 1, "params": params, "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
           "cpu": open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].strip(": \t"),
           "peak_host_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
           "peak_gpu_bytes": int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0,
           "included": "conversion, feature or positional-encoding construction, host-to-GPU transfer, forward pass",
           "excluded": "model construction and loading, dataset disk I/O, feature caches (bypassed)",
           "per_graph": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.limit:
        (OUT / f"latency_{a.model}.json").write_text(json.dumps(res, indent=1))
    tot = np.array([r["total"] for r in rows])
    print(a.model, "median", float(np.median(tot)), "p95", float(np.quantile(tot, 0.95)), "max", float(tot.max()), "rss", res["peak_host_rss_bytes"] / 2**20, "gpu", res["peak_gpu_bytes"] / 2**20)


if __name__ == "__main__":
    main()
