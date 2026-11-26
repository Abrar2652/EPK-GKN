#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, os, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",default="."); ap.add_argument("--workers",type=int,default=1); args=ap.parse_args()
    root=Path(args.root).resolve(); py=sys.executable
    jobs=[]
    for m in sorted((root/"manifests").glob("*.jsonl")):
        n=len(m.read_text().splitlines())
        jobs.extend((m,i) for i in range(n))
    def run(item):
        m,i=item
        cmd=[py,str(root/"scripts"/"run_task.py"),"--root",str(root),"--manifest",str(m),"--index",str(i)]
        return item,subprocess.run(cmd).returncode
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs=[ex.submit(run,j) for j in jobs]
        for f in as_completed(futs):
            (m,i),rc=f.result(); print(m.name,i,"OK" if rc==0 else f"FAIL({rc})",flush=True)
    subprocess.check_call([py,str(root/"scripts"/"aggregate.py"),"--root",str(root)])
    subprocess.check_call([py,str(root/"scripts"/"plot_results.py"),"--root",str(root)])

if __name__=="__main__": main()
