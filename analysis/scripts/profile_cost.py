#!/usr/bin/env python3
"""Cost profile of the REDDIT-BINARY headline configuration on the hardware of the follow-up runs.

Stages (each timed separately, repetitions stated in the output):
  preprocess   single-core feature construction for all 2,000 graphs, written to a fresh cache file
  load         deserializing that cache (first read and repeated reads)
  fit          the full validation grid on fold 0 from cached features (GPU), per-epoch and total
  predict      cached prediction on the held-out fold
  unseen       feature construction + prediction for each held-out graph processed alone
  gin          GIN with the main-suite grid on the same fold and GPU (matched fit cost)

    python profile_cost.py preprocess --model EPK-GKN --rep 0     (run one per pinned core)
    python profile_cost.py rest --device cuda:0
"""
from __future__ import annotations
import argparse, json, os, platform, statistics, time
from pathlib import Path
import numpy as np, torch
import revlib as L
from epkgkn.core import build_graph_features, save_feature_cache, load_feature_cache, pad_feature_collection
from epkgkn import training as T

DS = "REDDIT-BINARY"
OUT = L.RECORDS / "profile"
TMP = L.STORE / "profile_cache"


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def preprocess(model, rep):
    torch.set_num_threads(1)
    bundle = L.load_dataset(DS, L.ROOT / "data")
    spec = L.headline_spec(DS, model)
    t0 = time.perf_counter()
    feats = [build_graph_features(r, spec) for r in bundle.records]
    build = time.perf_counter() - t0
    TMP.mkdir(parents=True, exist_ok=True)
    path = TMP / f"{model}_rep{rep}.pt"
    t0 = time.perf_counter(); save_feature_cache(path, feats); save = time.perf_counter() - t0
    per = np.asarray([f.preprocessing_seconds for f in feats])
    n = np.asarray([r.n() for r in bundle.records])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"preprocess_{model}_rep{rep}.json").write_text(json.dumps({
        "model": model, "rep": rep, "build_seconds": build, "save_seconds": save, "cache_bytes": path.stat().st_size,
        "per_graph_seconds": {"median": float(np.median(per)), "p95": float(np.quantile(per, 0.95)), "max": float(per.max()), "sum": float(per.sum())},
        "largest_graph_nodes": int(n.max()), "threads": 1, "cpu": platform.processor() or open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].strip(": \t")}))
    print(model, rep, build)


def rest(device):
    dev = torch.device(device)
    bundle = L.load_dataset(DS, L.ROOT / "data")
    split = L.get_split(bundle, fold=0, seed=0)
    n = np.asarray([r.n() for r in bundle.records]); m = np.asarray([r.edge_index.shape[1] // 2 for r in bundle.records])
    grid = L.headline_grid(DS)
    res = {"dataset": DS, "fold": 0, "seed": 0, "gpu": torch.cuda.get_device_name(dev), "precision": "float32", "torch": torch.__version__,
           "cpu": open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].strip(": \t"),
           "graph_sizes": {"nodes_median": float(np.median(n)), "nodes_p95": float(np.quantile(n, 0.95)), "nodes_max": int(n.max()),
                           "edges_median": float(np.median(m)), "test_nodes_median": float(np.median(n[split["test"]])), "test_nodes_max": int(n[split["test"]].max())},
           "grid": grid, "models": {}}
    for model in ("HSP-GKN-reimpl", "EPK-GKN"):
        spec = L.headline_spec(DS, model)
        path = TMP / f"{model}_rep0.pt"
        loads = []
        for _ in range(5):
            t0 = time.perf_counter(); feats = load_feature_cache(path); loads.append(time.perf_counter() - t0)
        blocks, pooled, counts = pad_feature_collection(feats)
        fits = []
        for rep in range(3):
            sync(dev); t0 = time.perf_counter()
            out, mdl = L.run_arm(bundle, blocks, None, counts, split, grid, False, dev, 0)
            sync(dev); fits.append({"grid_seconds": time.perf_counter() - t0, "epochs_total": sum(c["epochs_ran"] for c in out["candidates"]),
                                    "train_seconds_total": sum(c["train_seconds"] for c in out["candidates"]), "test_accuracy": out["test_metric"],
                                    "params": out["param_count"]})
        for f in fits:
            f["ms_per_epoch"] = 1000 * f["train_seconds_total"] / f["epochs_total"]
        # cached prediction (batch 128), 30 repetitions after 5 warm-up passes
        test = np.asarray(split["test"])
        pred = []
        for i in range(35):
            sync(dev); t0 = time.perf_counter(); T._kernel_predict(mdl, blocks, None, test, dev, 128); sync(dev)
            if i >= 5:
                pred.append((time.perf_counter() - t0) / len(test))
        # unseen raw graph: build one graph's vector from scratch, then predict it alone
        mdl.eval(); per = []
        for gi in test:
            t0 = time.perf_counter()
            f = build_graph_features(bundle.records[int(gi)], spec)
            tb = time.perf_counter() - t0
            b = {r: f.blocks[r][None, :].to(dev) for r in mdl.lengths}
            sync(dev); t1 = time.perf_counter()
            with torch.no_grad():
                mdl(b)
            sync(dev); per.append((tb, time.perf_counter() - t1, int(n[gi])))
        per = np.asarray(per)
        res["models"][model] = {
            "cache_bytes": path.stat().st_size, "load_seconds_first": loads[0], "load_seconds_repeat_median": statistics.median(loads[1:]),
            "fit_repetitions": fits, "cached_predict_us_per_graph": {"median": 1e6 * statistics.median(pred), "min": 1e6 * min(pred), "max": 1e6 * max(pred)},
            "unseen_graph_seconds": {"build_median": float(np.median(per[:, 0])), "build_p95": float(np.quantile(per[:, 0], 0.95)), "build_max": float(per[:, 0].max()),
                                     "forward_median": float(np.median(per[:, 1])), "nodes_of_slowest": int(per[per[:, 0].argmax(), 2]), "graphs": int(len(per))}}
        print(model, json.dumps(res["models"][model]), flush=True)
    # GIN with the main-suite grid on the same fold and GPU
    from epkgkn.config import load_yaml, resolve_grid
    cfg = load_yaml(L.ROOT / "configs" / "suites" / "tu_main.yaml")
    job = next(j for j in cfg["jobs"] if j["name"] == "GIN")
    sync(dev); t0 = time.perf_counter()
    g = T.run_gnn_experiment(bundle, split, "gin", resolve_grid(job["grid"], DS, L.ROOT), dev, 0)
    sync(dev)
    res["gin"] = {"grid_seconds": time.perf_counter() - t0, "epochs_total": sum(c["epochs_ran"] for c in g["candidates"]),
                  "train_seconds_total": sum(c["train_seconds"] for c in g["candidates"]), "test_accuracy": g["test_metric"], "params": g["param_count"]}
    res["gin"]["ms_per_epoch"] = 1000 * res["gin"]["train_seconds_total"] / res["gin"]["epochs_total"]
    print("GIN", json.dumps(res["gin"]))
    (OUT / "profile_rest.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--model"); ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    preprocess(a.model, a.rep) if a.stage == "preprocess" else rest(a.device)
