#!/usr/bin/env python3
"""Path-rule extension: the other eleven TU datasets under the tie-averaged rule.

For every dataset of the main TU suite other than REDDIT-BINARY, the raw (HSP) and positional
default-lift (EPK) models are trained with the main-suite settings of that dataset, training-only
template allocation, ten outer folds, under both path rules (three training seeds per fold for the seven small datasets;
one seed, as in the main campaign, for NCI1, COLLAB, DD and REDDIT-MULTI-5K, whose runs are 10-30x costlier):
one representative path per pair (as in the main campaign) and tie-averaged paths.
The task list is fixed here before any run.

    python run_tu_tie.py --list
    python run_tu_tie.py --worker K --nworkers N --device cuda:0 [--datasets A,B]
"""
from __future__ import annotations
import argparse
from pathlib import Path
import torch
import revlib as L
from run_followup import Context, run_task, task_id

SEEDS = [0, 1, 2]


def task_list():
    return [dict(dataset=ds, source="master", arm=arm, path=path, alloc="train", fold=f, seed=s)
            for ds in L.TU_OTHER for f in range(10) for s in SEEDS for path in ("rep", "tie") for arm in ("raw", "full_pos")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true"); ap.add_argument("--worker", type=int, default=0); ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--datasets", default=None); ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--out", default=str(L.STORE / "tu_tie"))
    ap.add_argument("--seeds", default=None, help="comma-separated subset of training seeds")
    a = ap.parse_args()
    tasks = task_list()
    if a.datasets:
        keep = set(a.datasets.split(",")); tasks = [t for t in tasks if t["dataset"] in keep]
    if a.seeds:
        keep_s = {int(x) for x in a.seeds.split(",")}; tasks = [t for t in tasks if t["seed"] in keep_s]
    if a.list:
        print(len(tasks), "tasks"); return
    torch.set_num_threads(2)
    ctx = Context(a.device)
    mine = [t for i, t in enumerate(tasks) if i % a.nworkers == a.worker]
    for t in (reversed(mine) if a.reverse else mine):
        try:
            if run_task(ctx, t, Path(a.out)):
                print("done", task_id(t), flush=True)
        except Exception as e:
            import traceback
            print("FAILED", task_id(t), repr(e), flush=True); traceback.print_exc()


if __name__ == "__main__":
    main()
