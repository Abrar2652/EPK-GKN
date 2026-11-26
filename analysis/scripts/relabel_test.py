#!/usr/bin/env python3
"""Node-relabeling test of the backend that produces the benchmark predictions.

Sampling rule (fixed in this file before any output was inspected)
------------------------------------------------------------------
* Models: the HSP and EPK headline models retrained with the campaign protocol from the campaign's
  cached vectors (source = campaign_cache), one per REDDIT-BINARY outer fold and one per ZINC seed.
* REDDIT-BINARY: 100 held-out graphs, 10 per outer fold. Within a fold the test graphs are sorted by
  (number of nodes, graph id) and the graphs at the 10 evenly spaced ranks round(linspace(0, m-1, 10))
  are taken, so every fold covers its full size range. Each graph is scored only by the model of the
  fold in which it is held out, so the 100 graphs are 100 distinct units.
* ZINC: 100 test graphs at evenly spaced size ranks of the 1,000 test graphs, each scored by all five
  seed models. Seeds reuse the same graphs, so results are first averaged within graph.
* Ten random relabelings per graph, permutation k drawn from default_rng(sha256(dataset|graph|k)).
  Node attributes move with their vertices, the edge set is preserved, and each vector is rebuilt
  from the permuted raw graph with build_graph_features (no cache is read or written).
* Controls: identity permutation; graphs with unique shortest paths (20 extra tie-free held-out
  graphs per dataset, smallest ids first); tie-averaged and all-geodesic builders on graphs with at
  most 600 nodes.
* Tolerance: a vector counts as changed when its relative L2 change exceeds 1e-5 (float32 features).
  A zero original vector with a zero relabeled vector has change 0.
"""
from __future__ import annotations
import argparse, hashlib, json, multiprocessing as mp, time
from pathlib import Path
import numpy as np, torch
import revlib as L
from run_followup import task_id
from epkgkn.core import GraphRecord, build_graph_features, to_networkx

N_RELABEL, TOL = 10, 1e-5
_CTX = {}


def perm_for(dataset, gid, k, n):
    seed = int.from_bytes(hashlib.sha256(f"{dataset}|{gid}|{k}".encode()).digest()[:8], "little")
    return np.random.default_rng(seed).permutation(n)


def relabel(rec: GraphRecord, perm) -> GraphRecord:
    """New label of old vertex i is perm[i]; attributes move with their vertices."""
    p = torch.as_tensor(perm, dtype=torch.long)
    x = torch.empty_like(rec.x)
    x[p] = rec.x
    return GraphRecord(edge_index=p[rec.edge_index], x=x, y=rec.y, graph_id=rec.graph_id, num_nodes=rec.n())


def flat(feat):
    return torch.cat([feat.blocks[r] for r in sorted(feat.blocks)]).numpy()


def work(args):
    dataset, gi, k = args
    bundle, specs = _CTX[dataset]
    rec = bundle.records[gi]
    n = rec.n()
    r2 = rec if k < 0 else relabel(rec, perm_for(dataset, rec.graph_id, k, n))
    out = {"g": gi, "k": k, "n": n}
    t0 = time.perf_counter()
    for name, spec in specs.items():
        out[name] = flat(build_graph_features(r2, spec))
    out["seconds"] = time.perf_counter() - t0
    if n <= 600:  # invariant builders (positive control)
        g = to_networkx(r2)
        cutoff = specs["full_pos"].cutoff
        from epkgkn.core import enrich_node_features
        lift = enrich_node_features(r2.x.float(), g, specs["full_pos"]).double().numpy()
        for rule in ("tie", "all"):
            m, *_ = L.geodesic_matrices(n, list(g.edges()), cutoff, rule)
            out[f"inv_{rule}"] = L._pack(m, lift, cutoff).ravel()
    return out


def rel_change(a, b):
    na = float(np.linalg.norm(a))
    d = float(np.linalg.norm(a - b))
    return 0.0 if (na == 0 and d == 0) else d / max(na, 1e-30)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    ds = args.dataset
    cfg = L.HEADLINE[ds]
    bundle = L.load_dataset(ds, L.ROOT / "data")
    specs = {"raw": L.headline_spec(ds, "HSP-GKN-reimpl"), "full_pos": L.headline_spec(ds, "EPK-GKN")}
    _CTX[ds] = (bundle, specs)
    master = torch.load(L.master_path(ds, specs["full_pos"].cutoff))
    sizes = np.asarray([r.n() for r in bundle.records])
    tie_free = (master["tie_pairs"].numpy() == 0)

    # ---- sample (rule in the module docstring)
    sample, units = [], []  # units: (graph index, list of (fold, seed) models that score it)
    if ds == "ZINC":
        test = np.asarray(L.get_split(bundle)["test"])
        order = test[np.lexsort((test, sizes[test]))]
        pick = order[np.round(np.linspace(0, len(order) - 1, 100)).astype(int)]
        units = [(int(g), [(0, s) for s in cfg["campaign_seeds"]]) for g in pick]
        extra = [int(g) for g in np.sort(test) if tie_free[g] and g not in set(pick.tolist())][:20]
        units_extra = [(g, [(0, s) for s in cfg["campaign_seeds"]]) for g in extra]
    else:
        units_extra, extra_pool = [], []
        for f in range(cfg["folds"]):
            test = np.asarray(L.get_split(bundle, fold=f, seed=0)["test"])
            order = test[np.lexsort((test, sizes[test]))]
            pick = order[np.round(np.linspace(0, len(order) - 1, 10)).astype(int)]
            units += [(int(g), [(f, 0)]) for g in pick]
            extra_pool += [(int(g), f) for g in test]
        chosen = {g for g, _ in units}
        for g, f in sorted(extra_pool):
            if tie_free[g] and g not in chosen and len(units_extra) < 20:
                units_extra.append((g, [(f, 0)]))
    all_units = units + units_extra
    jobs = [(ds, g, k) for g, _ in all_units for k in range(-1, N_RELABEL)]
    jobs.sort(key=lambda j: -sizes[j[1]])
    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool:
        res = pool.map(work, jobs, chunksize=1)
    build_wall = time.time() - t0
    feats = {(r["g"], r["k"]): r for r in res}

    # ---- models and the campaign's cached vectors
    cached = {}
    for arm, model_name in (("raw", "HSP-GKN-reimpl"), ("full_pos", "EPK-GKN")):
        blocks, _, _, _, spec, _ = L.campaign_cache(ds, model_name)
        cached[arm] = torch.cat([blocks[r] for r in sorted(blocks)], dim=1).numpy()
    slices = {}
    for arm, spec in specs.items():
        q = cached[arm].shape[1] // (spec.cutoff * (spec.cutoff + 1) // 2)
        start, sl = 0, {}
        for r in range(1, spec.cutoff + 1):
            sl[r] = slice(start, start + q * r); start += q * r
        slices[arm] = sl
    models = {}
    ckdir = L.STORE / "followup" / "checkpoints"
    for arm in ("raw", "full_pos"):
        for f in range(cfg["folds"]):
            for s in cfg["campaign_seeds"]:
                t = dict(dataset=ds, source="campaign_cache", arm=arm, path="rep", alloc="collection", fold=f, seed=s)
                m, ck = L.load_checkpoint(ckdir / task_id(t))
                pred = np.load(str(ckdir / task_id(t)) + ".pred.npz")
                models[(arm, f, s)] = (m, {int(i): p for i, p in zip(pred["test_idx"], pred["test_pred"])})

    def predict(arm, f, s, vec):
        m, _ = models[(arm, f, s)]
        b = {r: torch.from_numpy(vec[sl][None, :]) for r, sl in slices[arm].items() if r in m.lengths}
        with torch.no_grad():
            return m(b).numpy()[0]

    y = bundle.y.numpy()
    report = {"dataset": ds, "n_relabelings": N_RELABEL, "tolerance": TOL, "graphs": len(units), "tie_free_control_graphs": len(units_extra),
              "feature_build_wall_seconds": build_wall, "backend": {"path_backend": "python-igraph get_shortest_paths(algorithm='dijkstra'), one path per ordered pair",
                                                                   "igraph_version": __import__("igraph").__version__},
              "dataset_tie_statistics": {"ordered_pairs_with_tied_shortest_paths": float(master["tie_pairs"].sum() / master["pairs"].sum()),
                                         "graphs_with_at_least_one_tie": float((master["tie_pairs"] > 0).float().mean())},
              "sample_sizes": {"min": int(min(sizes[g] for g, _ in units)), "median": float(np.median([sizes[g] for g, _ in units])), "max": int(max(sizes[g] for g, _ in units))},
              "sample_graphs_with_ties": int(sum(not tie_free[g] for g, _ in units))}
    per_graph = []
    checks = {"rebuilt_equals_cache_max_rel": 0.0, "rebuilt_prediction_equals_saved_max_abs": 0.0, "identity_max_rel": 0.0,
              "tie_free_max_rel": 0.0, "invariant_builder_max_rel": {"tie": 0.0, "all": 0.0}, "invariant_builder_graphs": 0}
    for g, ms in all_units:
        base = feats[(g, -1)]
        is_extra = (g, ms) in units_extra
        row = {"graph": g, "n": int(sizes[g]), "tie_free": bool(tie_free[g]), "control_only": is_extra}
        for arm in ("raw", "full_pos"):
            checks["rebuilt_equals_cache_max_rel"] = max(checks["rebuilt_equals_cache_max_rel"], rel_change(cached[arm][g], base[arm]))
            ch = [rel_change(base[arm], feats[(g, k)][arm]) for k in range(N_RELABEL)]
            row[f"{arm}_rel_change_mean"] = float(np.mean(ch)); row[f"{arm}_rel_change_max"] = float(np.max(ch))
            if tie_free[g]:
                checks["tie_free_max_rel"] = max(checks["tie_free_max_rel"], float(np.max(ch)))
            for f, s in ms:
                p0 = predict(arm, f, s, cached[arm][g])
                checks["rebuilt_prediction_equals_saved_max_abs"] = max(checks["rebuilt_prediction_equals_saved_max_abs"],
                                                                         float(np.abs(p0 - models[(arm, f, s)][1][g]).max()))
                pr = np.stack([predict(arm, f, s, feats[(g, k)][arm]) for k in range(N_RELABEL)])
                pb = predict(arm, f, s, base[arm])
                row.setdefault(f"{arm}_models", []).append({"fold": f, "seed": s, "base": pb.tolist(), "relabeled": pr.tolist()})
        for rule in ("tie", "all"):
            if f"inv_{rule}" in base:
                ch = max(rel_change(base[f"inv_{rule}"], feats[(g, k)][f"inv_{rule}"]) for k in range(N_RELABEL))
                checks["invariant_builder_max_rel"][rule] = max(checks["invariant_builder_max_rel"][rule], ch)
        checks["invariant_builder_graphs"] += int("inv_tie" in base)
        per_graph.append(row)
    report["checks"] = checks

    main_rows = [r for r in per_graph if not r["control_only"]]
    summ = {}
    for arm, name in (("raw", "HSP"), ("full_pos", "EPK")):
        rc = np.asarray([r[f"{arm}_rel_change_mean"] for r in main_rows])
        rmax = np.asarray([r[f"{arm}_rel_change_max"] for r in main_rows])
        s = {"fraction_graphs_vector_changed": float((rmax > TOL).mean()), "rel_change_median": float(np.median(rc)),
             "rel_change_p90": float(np.quantile(rc, 0.9)), "rel_change_p95": float(np.quantile(rc, 0.95)), "rel_change_max": float(rmax.max())}
        if ds == "ZINC":
            dpred = []; mae0 = []; mae1 = []
            for r in main_rows:
                yt = float(y[r["graph"]].ravel()[0])
                d = []; e0 = []; e1 = []
                for m in r[f"{arm}_models"]:
                    b = m["base"][0]; rel = np.asarray(m["relabeled"])[:, 0]
                    d.append(np.abs(rel - b).mean()); e0.append(abs(b - yt)); e1.append(np.abs(rel - yt).mean())
                dpred.append(np.mean(d)); mae0.append(np.mean(e0)); mae1.append(np.mean(e1))
            s.update({"abs_prediction_change_median": float(np.median(dpred)), "abs_prediction_change_p95": float(np.quantile(dpred, 0.95)),
                      "abs_prediction_change_mean": float(np.mean(dpred)), "sample_mae_original": float(np.mean(mae0)), "sample_mae_relabeled": float(np.mean(mae1)),
                      "paired_mae_change": float(np.mean(mae1) - np.mean(mae0)), "per_graph_abs_error": {"orig": mae0, "relab": mae1}})
        else:
            dp = []; flips = []; any_flip = []; acc0 = []; acc1 = []
            for r in main_rows:
                yt = int(y[r["graph"]])
                m = r[f"{arm}_models"][0]
                sm = lambda z: np.exp(z - z.max(-1, keepdims=True)) / np.exp(z - z.max(-1, keepdims=True)).sum(-1, keepdims=True)
                p0 = sm(np.asarray(m["base"]))[1]; pr = sm(np.asarray(m["relabeled"]))[:, 1]
                c0 = int(p0 > 0.5); cr = (pr > 0.5).astype(int)
                dp.append(np.abs(pr - p0).mean()); flips.append((cr != c0).mean()); any_flip.append(bool((cr != c0).any()))
                acc0.append(float(c0 == yt)); acc1.append(float((cr == yt).mean()))
            s.update({"abs_probability_change_median": float(np.median(dp)), "abs_probability_change_p95": float(np.quantile(dp, 0.95)),
                      "abs_probability_change_mean": float(np.mean(dp)), "decision_flip_rate": float(np.mean(flips)), "graphs_with_any_flip": int(np.sum(any_flip)),
                      "sample_accuracy_original": float(np.mean(acc0)), "sample_accuracy_relabeled": float(np.mean(acc1)),
                      "paired_accuracy_change": float(np.mean(acc1) - np.mean(acc0)), "per_graph_correct": {"orig": acc0, "relab": acc1}})
        summ[name] = s
    if ds == "ZINC":
        g0 = np.mean(summ["HSP"]["per_graph_abs_error"]["orig"]) - np.mean(summ["EPK"]["per_graph_abs_error"]["orig"])
        g1 = np.mean(summ["HSP"]["per_graph_abs_error"]["relab"]) - np.mean(summ["EPK"]["per_graph_abs_error"]["relab"])
    else:
        g0 = np.mean(summ["EPK"]["per_graph_correct"]["orig"]) - np.mean(summ["HSP"]["per_graph_correct"]["orig"])
        g1 = np.mean(summ["EPK"]["per_graph_correct"]["relab"]) - np.mean(summ["HSP"]["per_graph_correct"]["relab"])
    report["summary"] = summ
    report["epk_gain_on_sample"] = {"original_labeling": float(g0), "relabeled_mean": float(g1)}
    out = L.RECORDS / "relabel"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{ds}_relabel_report.json").write_text(json.dumps(report, indent=1))
    (out / f"{ds}_relabel_per_graph.json").write_text(json.dumps(per_graph))
    slim = {k: ({kk: vv for kk, vv in v.items() if not kk.startswith("per_graph")} if isinstance(v, dict) else v) for k, v in summ.items()}
    print(json.dumps({"checks": checks, "summary": slim, "gain": report["epk_gain_on_sample"], "ties": report["dataset_tie_statistics"],
                      "sample": report["sample_sizes"], "sample_graphs_with_ties": report["sample_graphs_with_ties"], "wall": build_wall}, indent=1))


if __name__ == "__main__":
    main()
