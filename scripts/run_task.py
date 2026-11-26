#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, os, sys, time, traceback
from pathlib import Path


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=".")
    ap.add_argument("--manifest",required=True)
    ap.add_argument("--index",type=int,required=True)
    ap.add_argument("--device",default="auto")
    args=ap.parse_args()
    root=Path(args.root).resolve()
    sys.path.insert(0,str(root/"src"))
    from epkgkn.runner import run_row
    lines=Path(args.manifest).read_text().splitlines()
    row=json.loads(lines[args.index])
    suite=Path(row["suite_config"]).stem
    outdir=root/"results"/suite; outdir.mkdir(parents=True,exist_ok=True)
    key=f"{args.index:06d}_{row['dataset']}_j{row['job_index']}_f{row['fold']}_s{row['seed']}"
    outfile=outdir/f"{key}.json"
    if outfile.exists() and os.environ.get("FORCE_RERUN","0")!="1":
        print(f"SKIP existing {outfile}")
        return
    started=time.time()
    try:
        result=run_row(row,root,args.device)
        result["manifest_index"]=args.index
        result["wall_seconds"]=time.time()-started
        result["status"]="ok"
        outfile.write_text(json.dumps(result,indent=2,default=str))
        print(f"WROTE {outfile}")
    except Exception as e:
        err={"status":"error","error":repr(e),"traceback":traceback.format_exc(),"row":row,"wall_seconds":time.time()-started}
        outfile.write_text(json.dumps(err,indent=2))
        print(err["traceback"],file=sys.stderr)
        raise

if __name__=="__main__": main()
