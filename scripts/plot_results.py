#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def savefig(path):
    plt.tight_layout(); plt.savefig(path,dpi=220,bbox_inches="tight"); plt.close()


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",default="."); args=ap.parse_args()
    root=Path(args.root).resolve(); out=root/"paper_outputs"; csv=out/"all_runs.csv"
    if not csv.exists(): print("Run aggregate first"); return
    df=pd.read_csv(csv)
    # Placement figure
    g=df[df.suite=="placement"]
    if len(g):
        p=g.groupby(["dataset","model"]).test_metric.mean().unstack()
        p.plot(kind="bar",figsize=(12,5)); plt.ylabel("test metric"); plt.title("Inside-path placement controls")
        savefig(out/"placement_ablation.png")
    # Feature degradation delta
    g=df[df.suite=="feature_degradation"]
    if len(g) and "sweep_evidence_keep_prob" in g:
        h=g[g.model.str.startswith("HSP-under",na=False)].groupby(["dataset","sweep_evidence_keep_prob"]).test_metric.mean()
        e=g[g.model.str.startswith("EPK-under",na=False)].groupby(["dataset","sweep_evidence_keep_prob"]).test_metric.mean()
        d=(e-h).dropna()
        if len(d):
            for ds in d.index.get_level_values(0).unique():
                s=d.loc[ds]; plt.plot(s.index,s.values,marker="o",label=ds)
            plt.axhline(0,linewidth=1); plt.xlabel("fraction of raw evidence retained"); plt.ylabel("EPK - HSP metric"); plt.legend()
            savefig(out/"feature_degradation_delta.png")
    # Efficiency
    g=df[df.suite=="efficiency"]
    if len(g):
        q=g.groupby(["dataset","model"])[["preprocess_seconds_sum","train_seconds","inference_seconds","rss_delta_bytes","gpu_peak_bytes"]].mean().reset_index()
        q.to_csv(out/"efficiency_plot_summary.csv",index=False)  # aggregate.py owns efficiency_table.csv
        q.pivot(index="dataset",columns="model",values="train_seconds").plot(kind="bar",figsize=(12,5)); plt.ylabel("training seconds")
        savefig(out/"efficiency_training_time.png")
    # Convergence histories from raw JSON (selected candidate history).
    hist=[]
    for p in (root/"results"/"convergence").glob("*.json"):
        d=json.loads(p.read_text())
        if d.get("status")!="ok": continue
        for h in d.get("history",[]): hist.append({"dataset":d["dataset"],"model":d["model"],"fold":d["fold"],**h})
    if hist:
        hdf=pd.DataFrame(hist)
        for ds,gg in hdf.groupby("dataset"):
            for model,mm in gg.groupby("model"):
                s=mm.groupby("epoch").val.mean(); plt.plot(s.index,s.values,label=model)
            plt.xlabel("epoch"); plt.ylabel("validation metric"); plt.title(ds); plt.legend(); savefig(out/f"convergence_{ds}.png")
    print(f"Figures written to {out}")

if __name__=="__main__": main()
