#!/usr/bin/env python3
"""Full held-out relabeling pass (extension of relabel_test.py, same permutation generator).

Every held-out graph is relabeled three times (k = 0, 1, 2), both feature vectors are rebuilt from
the permuted raw graph, and the frozen headline models score them. REDDIT-BINARY: each of the 2,000
graphs is scored by the model of the outer fold in which it is a test graph. ZINC: each of the 1,000
test graphs is scored by all five seed models. The test metric is then recomputed per fold / seed
for every relabeling, so the enrichment effect under relabeling is on the same footing as the
headline effect.
"""
from __future__ import annotations
import argparse, json, multiprocessing as mp, time
import numpy as np, torch
import revlib as L
import relabel_test as RT
from run_followup import task_id
from epkgkn.core import build_graph_features
from epkgkn import training as T

K = 3


def work(args):
    ds, gi, k = args
    bundle, specs = RT._CTX[ds]
    rec = bundle.records[gi]
    r2 = RT.relabel(rec, RT.perm_for(ds, rec.graph_id, k, rec.n()))
    return gi, k, {name: RT.flat(build_graph_features(r2, spec)) for name, spec in specs.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(); ds = a.dataset
    cfg = L.HEADLINE[ds]
    bundle = L.load_dataset(ds, L.ROOT / "data")
    specs = {"raw": L.headline_spec(ds, "HSP-GKN-reimpl"), "full_pos": L.headline_spec(ds, "EPK-GKN")}
    RT._CTX[ds] = (bundle, specs)
    sizes = np.asarray([r.n() for r in bundle.records])
    if ds == "ZINC":
        scored = {int(g): [(0, s) for s in cfg["campaign_seeds"]] for g in L.get_split(bundle)["test"]}
    else:
        scored = {}
        for f in range(cfg["folds"]):
            for g in L.get_split(bundle, fold=f, seed=0)["test"]:
                scored[int(g)] = [(f, 0)]
    jobs = sorted([(ds, g, k) for g in scored for k in range(K)], key=lambda j: -sizes[j[1]])
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as pool:
        res = pool.map(work, jobs, chunksize=1)
    wall = time.time() - t0
    feats = {(g, k): v for g, k, v in res}
    ckdir = L.STORE / "followup" / "checkpoints"
    y = bundle.y.numpy()
    out = {"dataset": ds, "relabelings": K, "graphs": len(scored), "build_wall_seconds": wall, "workers": a.workers, "units": []}
    flips = {"raw": [], "full_pos": []}; changed = {"raw": [], "full_pos": []}
    cached = {}
    for arm, name in (("raw", "HSP-GKN-reimpl"), ("full_pos", "EPK-GKN")):
        blocks, *_ = L.campaign_cache(ds, name)
        cached[arm] = torch.cat([blocks[r] for r in sorted(blocks)], dim=1).numpy()
    for f in range(cfg["folds"]):
        for s in cfg["campaign_seeds"]:
            unit = {"fold": f, "seed": s}
            graphs = sorted(g for g, ms in scored.items() if (f, s) in ms)
            for arm in ("raw", "full_pos"):
                spec = specs[arm]
                model, ck = L.load_checkpoint(ckdir / task_id(dict(dataset=ds, source="campaign_cache", arm=arm, path="rep", alloc="collection", fold=f, seed=s)))
                q = cached[arm].shape[1] // (spec.cutoff * (spec.cutoff + 1) // 2)
                sl, start = {}, 0
                for r in range(1, spec.cutoff + 1):
                    sl[r] = slice(start, start + q * r); start += q * r

                def predict(mat):
                    with torch.no_grad():
                        return model({r: torch.from_numpy(mat[:, s_]) for r, s_ in sl.items() if r in model.lengths}).numpy()
                base = predict(cached[arm][graphs])
                unit[f"{arm}_original"] = T.metric_value(bundle.metric, y[graphs], base)
                vals = []
                for k in range(K):
                    mat = np.stack([feats[(g, k)][arm] for g in graphs])
                    p = predict(mat)
                    vals.append(T.metric_value(bundle.metric, y[graphs], p))
                    rel = np.linalg.norm(mat - cached[arm][graphs], axis=1) / np.maximum(np.linalg.norm(cached[arm][graphs], axis=1), 1e-30)
                    changed[arm].append(rel > RT.TOL)
                    if ds != "ZINC":
                        flips[arm].append(p.argmax(1) != base.argmax(1))
                    else:
                        flips[arm].append(np.abs(p - base).ravel())
                unit[f"{arm}_relabeled"] = vals
            out["units"].append(unit)
    sign = -1.0 if ds == "ZINC" else 1.0
    u = out["units"]
    g0 = np.asarray([sign * (x["full_pos_original"] - x["raw_original"]) for x in u])
    gk = np.asarray([[sign * (x["full_pos_relabeled"][k] - x["raw_relabeled"][k]) for k in range(K)] for x in u])
    summ = {"gain_original_units": g0.tolist(), "gain_relabeled_units_mean": gk.mean(1).tolist(), "gain_original_mean": float(g0.mean()),
            "gain_relabeled_mean": float(gk.mean()), "gain_relabeled_per_relabeling": gk.mean(0).tolist()}
    if ds == "ZINC":
        m, lo, hi = L.seed_bootstrap_interval(gk.mean(1)); summ["gain_relabeled_interval"] = [lo, hi]
    else:
        m, lo, hi, p = L.corrected_t_interval(gk.mean(1)); summ["gain_relabeled_interval"] = [lo, hi]; summ["gain_relabeled_p"] = p
        summ["gain_relabeled_wtl"] = [int((gk.mean(1) > 1e-12).sum()), int((abs(gk.mean(1)) <= 1e-12).sum()), int((gk.mean(1) < -1e-12).sum())]
    for arm, name in (("raw", "HSP"), ("full_pos", "EPK")):
        o = np.asarray([x[f"{arm}_original"] for x in u]); r = np.asarray([x[f"{arm}_relabeled"] for x in u])
        summ[name] = {"metric_original": float(o.mean()), "metric_relabeled": float(r.mean()), "change": float(r.mean() - o.mean()),
                      "change_per_unit": (r.mean(1) - o).tolist(), "fraction_vectors_changed": float(np.concatenate(changed[arm]).mean())}
        fl = np.concatenate(flips[arm])
        if ds == "ZINC":
            summ[name].update({"abs_prediction_change_median": float(np.median(fl)), "abs_prediction_change_mean": float(fl.mean()), "abs_prediction_change_p95": float(np.quantile(fl, 0.95))})
        else:
            summ[name]["decision_flip_rate"] = float(fl.mean())
    out["summary"] = summ
    (L.RECORDS / "relabel").mkdir(parents=True, exist_ok=True)
    (L.RECORDS / "relabel" / f"{ds}_relabel_full.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(summ, indent=1)); print("wall", wall)


if __name__ == "__main__":
    main()
