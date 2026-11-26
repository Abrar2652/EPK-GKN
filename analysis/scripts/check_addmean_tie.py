#!/usr/bin/env python3
"""Pre-training checks for the tie-averaged added-channel comparison on ZINC.

    python check_addmean_tie.py            -> analysis/records/addmean_tie/precheck.json

Arms: full_pos (all positions) and full_addmean (raw rows untouched; every added row replaced, within each path
length, by its mean over positions), both built from tie-averaged position counts (all ordered pairs, weight
1 / number of shortest paths), followed by the usual graph-vector normalization.
Checks, each with its maximum residual (tolerance 1e-6; the arms are float32 as in training):
  1. relabeling: permuting vertex indices together with attributes leaves both final graph vectors unchanged;
  2. raw rows are identical in the two arms before normalization;
  3. every length total of every channel is identical in the two arms before normalization;
  4. the intervention changes at least one non-constant added block;
  5. the archived full-position tie-averaged models reproduce their saved predictions from their checkpoints.
Run on one synthetic graph with tied shortest paths and on a seeded sample of ZINC molecules.
"""
from __future__ import annotations
import json, sys
import numpy as np, torch
import revlib as L

DS = "ZINC"
OUT = L.RECORDS / "addmean_tie"


def arms_for(edge_index, x, n, cutoff):
    r = L.master_for_record((edge_index, x, n, cutoff, True))
    m = {"cutoff": cutoff, "x_dim": int(x.shape[1]), "tie": torch.from_numpy(r["tie"])[None]}
    out = {}
    for arm in ("full_pos", "full_addmean"):
        raw, _, _ = L.make_arm(m, arm, "tie", False, None)
        nrm, _, _ = L.make_arm(m, arm, "tie", True, None)
        out[arm] = (torch.cat([raw[k].double() for k in sorted(raw)], 1)[0], torch.cat([nrm[k].double() for k in sorted(nrm)], 1)[0])
    return out, m


def blocks_of(vec, q, cutoff):
    out, o = {}, 0
    for r in range(1, cutoff + 1):
        out[r] = vec[o:o + q * r].reshape(r, q).T  # channels x positions (vector is position-major)
        o += q * r
    return out


def check_graph(edge_index, x, n, cutoff, rng, n_perm=3):
    xd = int(x.shape[1]); q = 3 * xd + 3
    a, _ = arms_for(edge_index, x, n, cutoff)
    res = {"perm": 0.0, "raw_rows": 0.0, "length_totals": 0.0, "changed_nonconstant_added_blocks": 0, "nonconstant_added_blocks": 0}
    bp, ba = blocks_of(a["full_pos"][0], q, cutoff), blocks_of(a["full_addmean"][0], q, cutoff)
    for r in bp:
        res["raw_rows"] = max(res["raw_rows"], float((bp[r][:xd] - ba[r][:xd]).abs().max()))
        res["length_totals"] = max(res["length_totals"], float((bp[r].sum(1) - ba[r].sum(1)).abs().max() / max(1.0, float(bp[r].sum(1).abs().max()))))
        add = bp[r][xd:]
        nonconst = (add.max(1).values - add.min(1).values) > 1e-9 * max(1.0, float(add.abs().max()))
        res["nonconstant_added_blocks"] += int(nonconst.any())
        res["changed_nonconstant_added_blocks"] += int(((bp[r][xd:] - ba[r][xd:]).abs().max(1).values[nonconst] > 1e-9).any()) if nonconst.any() else 0
        assert float((ba[r][xd:] - ba[r][xd:].mean(1, keepdim=True)).abs().max()) < 1e-9  # added rows are constant over positions
    for _ in range(n_perm):
        p = torch.as_tensor(rng.permutation(n))  # new label of old vertex i is p[i]
        inv = torch.empty_like(p); inv[p] = torch.arange(n)
        b, _ = arms_for(p[edge_index], x[inv], n, cutoff)
        for arm in a:
            res["perm"] = max(res["perm"], float((a[arm][1] - b[arm][1]).abs().max()))
    return res


def main():
    torch.set_num_threads(4)
    rng = np.random.default_rng(20261126)
    bundle = L.load_dataset(DS, L.ROOT / "data")
    spec = L.headline_spec(DS, "EPK-GKN")
    master = torch.load(L.master_path(DS, spec.cutoff), weights_only=False)
    cutoff = int(master["cutoff"]); xd = int(master["x_dim"])
    out = {"dataset": DS, "cutoff": cutoff, "x_dim": xd, "tolerance": 1e-6,
           "precision_note": "arms are single-precision tensors, as in training; residuals near 1e-8 are float32 rounding"}
    # synthetic graph with many tied shortest paths: 3 x 3 grid plus a pendant vertex, random one-hot attributes
    und = [(0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8), (0, 3), (3, 6), (1, 4), (4, 7), (2, 5), (5, 8), (8, 9)]
    ei = torch.tensor(und + [(b, a) for a, b in und]).T
    x = torch.zeros((10, xd)); x[torch.arange(10), torch.as_tensor(rng.integers(0, 4, 10))] = 1.0
    r0 = L.master_for_record((ei, x, 10, cutoff, True))
    out["synthetic_tied_graph"] = check_graph(ei, x, 10, cutoff, rng) | {"tied_pairs": int(r0["tie_pairs"]), "pairs": int(r0["pairs"])}
    # seeded sample of ZINC molecules (training, validation and test graphs mixed)
    ids = sorted(int(i) for i in rng.choice(len(bundle.records), size=60, replace=False))
    agg = {"perm": 0.0, "raw_rows": 0.0, "length_totals": 0.0, "changed_nonconstant_added_blocks": 0, "nonconstant_added_blocks": 0, "stored_tensor": 0.0}
    for gi in ids:
        rec = bundle.records[gi]
        c = check_graph(rec.edge_index, rec.x, rec.n(), cutoff, rng)
        for k in ("perm", "raw_rows", "length_totals"):
            agg[k] = max(agg[k], c[k])
        for k in ("changed_nonconstant_added_blocks", "nonconstant_added_blocks"):
            agg[k] += c[k]
        # the stored tensor used for training equals a fresh build of this graph
        fresh = torch.from_numpy(L.master_for_record((rec.edge_index, rec.x, rec.n(), cutoff, True))["tie"])
        agg["stored_tensor"] = max(agg["stored_tensor"], float((fresh - master["tie"][gi]).abs().max()))
    out["zinc_sample"] = agg | {"graphs": len(ids), "graph_ids": ids,
                                "graphs_with_tied_pairs": int(sum(int(master["tie_pairs"][g]) > 0 for g in ids))}
    # archived full-position tie-averaged models: checkpoint -> saved predictions
    from epkgkn import training as T
    blocks, _, _ = L.make_arm(master, "full_pos", "tie", spec.normalize_graph, None)
    split = L.get_split(bundle, fold=0, seed=0)
    worst = 0.0
    for s in range(5):
        pre = L.STORE / "followup" / "checkpoints" / f"{DS}__master__full_pos__tie__train__f0_s{s}"
        mdl, ck = L.load_checkpoint(pre, "cpu")
        z = np.load(str(pre) + ".pred.npz")
        assert np.array_equal(z["test_idx"], np.asarray(split["test"]))
        pred = T._kernel_predict(mdl, blocks, None, np.asarray(split["test"]), torch.device("cpu"), 256).numpy()
        worst = max(worst, float(np.abs(pred - z["test_pred"]).max()))
    out["archived_full_position_models"] = {"seeds": 5, "max_abs_prediction_difference_from_checkpoint": worst}
    tol = out["tolerance"]
    ok = (out["synthetic_tied_graph"]["perm"] < tol and agg["perm"] < tol and agg["raw_rows"] == 0.0 and agg["length_totals"] < tol
          and out["synthetic_tied_graph"]["length_totals"] < tol and agg["stored_tensor"] == 0.0
          and out["synthetic_tied_graph"]["changed_nonconstant_added_blocks"] > 0 and agg["changed_nonconstant_added_blocks"] > 0 and worst < 1e-4)
    out["all_checks_passed"] = bool(ok)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "precheck.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "zinc_sample"}, indent=1)); print({k: v for k, v in agg.items()})
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
