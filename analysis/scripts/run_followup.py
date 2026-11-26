#!/usr/bin/env python3
"""Follow-up training runs (replication of the headline pairs, allocation audit, placement arms).

    python run_followup.py --list                 # print the fixed task list
    python run_followup.py --worker K --nworkers N --device cuda:0

Every task is one (dataset, source, arm, path rule, allocation scope, fold, seed). The protocol
(grid, cutoff, normalization, epochs, patience, seeds) is read from the campaign suite files and is
fixed here before any follow-up run is executed. Finished tasks are skipped.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch
import revlib as L

SUITE_ARMS = ["raw", "raw_gpool", "full_len", "full_len_pm", "full_meanrep", "full_pos", "prop_pos", "struct_pos",
              "full_shuf_graph", "full_shuf_shared"]
TIE_ARMS = ["raw", "full_len", "full_pos"]


def task_list():
    tasks = []
    for ds, cfg in L.HEADLINE.items():
        folds = range(cfg["folds"])
        # (1) replication of the campaign's headline runs from the campaign's own cached vectors
        for arm in ("raw", "full_pos"):
            for f in folds:
                for s in cfg["campaign_seeds"]:
                    tasks.append(dict(dataset=ds, source="campaign_cache", arm=arm, path="rep", alloc="collection", fold=f, seed=s))
        for f in folds:
            for s in cfg["followup_seeds"]:
                # (2) same protocol from the shared master tensor: collection-wide versus training-only allocation
                for arm in ("raw", "full_pos"):
                    tasks.append(dict(dataset=ds, source="master", arm=arm, path="rep", alloc="collection", fold=f, seed=s))
                # (3) placement arms, training-only allocation, campaign path rule
                for arm in SUITE_ARMS:
                    tasks.append(dict(dataset=ds, source="master", arm=arm, path="rep", alloc="train", fold=f, seed=s))
                # (4) relabeling-invariant tie-averaged path rule
                for arm in TIE_ARMS:
                    tasks.append(dict(dataset=ds, source="master", arm=arm, path="tie", alloc="train", fold=f, seed=s))
    # (5) added after the main follow-up had been read: raw path blocks untouched,
    #     added channels averaged over positions within each length; same head shape and grid as full_pos.
    for ds, cfg in L.HEADLINE.items():
        for f in range(cfg["folds"]):
            for s in cfg["followup_seeds"]:
                tasks.append(dict(dataset=ds, source="master", arm="full_addmean", path="rep", alloc="train", fold=f, seed=s))
    # (6) added-channel control under the tie-averaged rule on ZINC (five seeds), paired with the tie-averaged
    #     positional runs of group (4): same split, seeds, head shape, grid and early stopping.
    cfg = L.HEADLINE["ZINC"]
    for f in range(cfg["folds"]):
        for s in cfg["followup_seeds"]:
            tasks.append(dict(dataset="ZINC", source="master", arm="full_addmean", path="tie", alloc="train", fold=f, seed=s))
    return tasks


def task_id(t):
    return f"{t['dataset']}__{t['source']}__{t['arm']}__{t['path']}__{t['alloc']}__f{t['fold']}_s{t['seed']}"


class Context:
    def __init__(self, device):
        self.device = torch.device(device)
        self.bundles, self.masters, self.arms, self.camp = {}, {}, {}, {}

    def bundle(self, ds):
        if ds not in self.bundles:
            self.bundles[ds] = L.load_dataset(ds, L.ROOT / "data")
        return self.bundles[ds]

    def master(self, ds):
        if ds not in self.masters:
            self.masters[ds] = torch.load(L.master_path(ds, L.headline_spec(ds, "EPK-GKN").cutoff))
        return self.masters[ds]

    def features(self, t):
        ds = t["dataset"]
        if t["source"] == "campaign_cache":
            key = (ds, t["arm"])
            if key not in self.camp:
                model = "HSP-GKN-reimpl" if t["arm"] == "raw" else "EPK-GKN"
                blocks, pooled, counts, per_graph, spec, path = L.campaign_cache(ds, model)
                assert counts == L.counts_for(per_graph, None)
                self.camp[key] = (blocks, None, False, per_graph)
            return self.camp[key]
        key = (ds, t["arm"], t["path"])
        if key not in self.arms:
            m = self.master(ds)
            spec = L.headline_spec(ds, "EPK-GKN")
            gids = [r.graph_id for r in self.bundle(ds).records]
            blocks, pooled, use_pool = L.make_arm(m, t["arm"], t["path"], spec.normalize_graph, gids)
            self.arms[key] = (blocks, pooled, use_pool, m["counts"].numpy())
        return self.arms[key]


def run_task(ctx: Context, t: dict, outdir: Path):
    tid = task_id(t)
    rec_path = outdir / "records" / f"{tid}.json"
    if rec_path.exists():
        return False
    ds = t["dataset"]
    bundle = ctx.bundle(ds)
    split = L.get_split(bundle, fold=t["fold"], seed=t["seed"])
    blocks, pooled, use_pool, per_graph = ctx.features(t)
    counts = L.counts_for(per_graph, None if t["alloc"] == "collection" else split["train"])
    grid = dict(L.headline_grid(ds))
    extra = {}
    if t["arm"] == "full_len_pm":
        # widen the length-only model until its trainable parameter count matches the positional model
        h0 = int(grid["total_hidden"][0])
        pos_blocks = ctx.features(dict(t, arm="full_pos"))[0]
        target = L.param_count_for(pos_blocks, L.allocate_template_channels(counts, h0), bundle.output_dim)
        hm = L.matched_hidden(blocks, counts, bundle.output_dim, target, h0)
        grid["total_hidden"] = [hm]
        extra = {"matched_total_hidden": hm, "target_param_count": target}
    t0 = time.time()
    res, _ = L.run_arm(bundle, blocks, pooled, counts, split, grid, use_pool, ctx.device, t["seed"],
                       save_prefix=outdir / "checkpoints" / tid)
    res.update(t)
    res.update(extra)
    res.update({"task_id": tid, "metric": bundle.metric, "split_sha": L.split_hash(split), "allocation_counts": counts,
                "feature_dim": int(sum(v.shape[1] for v in blocks.values())), "wall_seconds": time.time() - t0,
                "device_name": torch.cuda.get_device_name(ctx.device) if ctx.device.type == "cuda" else "cpu", "status": "ok"})
    rec_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = rec_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1, default=str))
    tmp.rename(rec_path)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--reverse", action="store_true", help="walk this worker's share from the end (second worker on the same share)")
    ap.add_argument("--out", default=str(L.STORE / "followup"))
    args = ap.parse_args()
    tasks = task_list()
    if args.dataset:
        tasks = [t for t in tasks if t["dataset"] == args.dataset]
    if args.list:
        for t in tasks:
            print(task_id(t))
        print(len(tasks), "tasks")
        return
    torch.set_num_threads(2)
    ctx = Context(args.device)
    mine = [t for i, t in enumerate(tasks) if i % args.nworkers == args.worker]
    for t in (reversed(mine) if args.reverse else mine):
        try:
            if run_task(ctx, t, Path(args.out)):
                print("done", task_id(t), flush=True)
        except Exception as e:  # keep the pool alive; failures are re-attempted on the next launch
            import traceback
            print("FAILED", task_id(t), repr(e), flush=True)
            traceback.print_exc()


if __name__ == "__main__":
    main()
