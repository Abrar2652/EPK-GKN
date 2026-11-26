#!/usr/bin/env python3
"""Implementation checks for the follow-up arms.

1. Arms derived from the shared tensor reproduce the main campaign's stored vectors (raw, positional).
2. Fixed permutation is an invertible reindexing: permuting the input columns of a trained positional
   model and its template weights in the same way reproduces its predictions.
3. Block-mean-repeated equals length-sum / r in every column (before normalization).
4. Restoring a saved checkpoint reproduces the stored validation metric and test predictions.
5. Run-to-run variation: the same task executed twice on the same GPU.
"""
from __future__ import annotations
import hashlib, json, sys
import numpy as np, torch
import revlib as L
from run_followup import task_id
from epkgkn import training as T

out = {}
dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cuda:0")
for ds in ("REDDIT-BINARY", "ZINC"):
    spec = L.headline_spec(ds, "EPK-GKN")
    master = torch.load(L.master_path(ds, spec.cutoff))
    bundle = L.load_dataset(ds, L.ROOT / "data")
    ent = {}
    for arm, model in (("raw", "HSP-GKN-reimpl"), ("full_pos", "EPK-GKN")):
        cb, _, counts, per_graph, _, _ = L.campaign_cache(ds, model)
        mb, _, _ = L.make_arm(master, arm, "rep", spec.normalize_graph)
        ent[f"{arm}_max_abs_diff_vs_campaign_vectors"] = max(float((cb[r] - mb[r]).abs().max()) for r in cb)
        assert (per_graph == master["counts"].numpy()).all()
    # (3) mean-repeat versus length sum
    ln, _, _ = L.make_arm(master, "full_len", "rep", False); mr, _, _ = L.make_arm(master, "full_meanrep", "rep", False)
    q = ln[1].shape[1]
    ent["meanrep_equals_lensum_over_r_max_abs"] = max(float((mr[r].reshape(-1, r, q) - (ln[r] / r)[:, None, :]).abs().max()) for r in ln)
    # (2) fixed permutation is a reindexing
    fold, seed = 0, 0
    t = dict(dataset=ds, source="master", arm="full_pos", path="rep", alloc="train", fold=fold, seed=seed)
    model, ck = L.load_checkpoint(L.STORE / "followup" / "checkpoints" / task_id(t))
    pos, _, _ = L.make_arm(master, "full_pos", "rep", spec.normalize_graph)
    shf, _, _ = L.make_arm(master, "full_shuf_shared", "rep", spec.normalize_graph)
    split = L.get_split(bundle, fold=fold, seed=seed)
    idx = torch.as_tensor(np.asarray(split["test"]))
    with torch.no_grad():
        ref = model({r: pos[r][idx] for r in model.lengths})
        rng = np.random.default_rng(int(hashlib.sha1(b"shared-position-permutation").hexdigest()[:8], 16))
        perms = {r: rng.permutation(r) for r in range(1, spec.cutoff + 1)}
        for r in model.lengths:
            w = model.templates[str(r)].weight  # [h_r, r*q], position-major
            h = w.shape[0]
            model.templates[str(r)].weight.copy_(w.reshape(h, r, -1)[:, perms[r], :].reshape(h, -1))
        got = model({r: shf[r][idx] for r in model.lengths})
    ent["fixed_permutation_max_abs_output_diff"] = float((ref - got).abs().max())
    # (4) checkpoint restoration
    pred = np.load(str(L.STORE / "followup" / "checkpoints" / task_id(t)) + ".pred.npz")
    rec = json.loads((L.STORE / "followup" / "records" / f"{task_id(t)}.json").read_text())
    ent["restored_test_prediction_max_abs_diff"] = float(np.abs(ref.numpy() - pred["test_pred"]).max())
    ent["stored_val_metric_minus_recomputed"] = float(rec["val_metric"] - T.metric_value(bundle.metric, bundle.y.numpy()[pred["val_idx"]], pred["val_pred"]))
    # (5) run-to-run variation on one GPU
    grid = L.headline_grid(ds)
    counts = L.counts_for(master["counts"].numpy(), split["train"])
    runs = [L.run_arm(bundle, pos, None, counts, split, grid, False, dev, seed)[0] for _ in range(2)]
    ent["same_gpu_repeat"] = {"test_metric": [r["test_metric"] for r in runs], "best_epoch": [r["best_epoch"] for r in runs],
                              "first_epoch_loss": [r["candidates"][0]["history_head"][0]["loss"] for r in runs],
                              "identical": runs[0]["test_metric"] == runs[1]["test_metric"] and runs[0]["best_epoch"] == runs[1]["best_epoch"],
                              "stored_record_test_metric": rec["test_metric"]}
    out[ds] = ent
    print(ds, json.dumps(ent), flush=True)
(L.RECORDS / "implementation_checks.json").write_text(json.dumps(out, indent=1))
