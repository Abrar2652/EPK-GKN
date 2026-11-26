#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys
from pathlib import Path


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",default="."); ap.add_argument("--manifest-dir",default="manifests"); args=ap.parse_args()
    root=Path(args.root).resolve(); sys.path.insert(0,str(root/"src"))
    from epkgkn.data import load_dataset
    datasets=set()
    for p in (root/args.manifest_dir).glob("*.jsonl"):
        for line in p.read_text().splitlines(): datasets.add(json.loads(line)["dataset"])
    for ds in sorted(datasets):
        print(f"[prefetch] {ds}",flush=True)
        b=load_dataset(ds,root/"data")
        print(f"[prefetch] {ds}: {len(b.records)} graphs, task={b.task_type}, metric={b.metric}",flush=True)
    print("PREFETCH COMPLETE")

if __name__=="__main__": main()
