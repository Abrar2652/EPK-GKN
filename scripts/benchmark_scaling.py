#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, time, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import networkx as nx
import matplotlib.pyplot as plt


def record_from_nx(g, d, seed=0):
    from epkgkn.core import GraphRecord
    edges=list(g.edges()); ei=[]
    for u,v in edges: ei.extend([(u,v),(v,u)])
    edge_index=torch.tensor(ei,dtype=torch.long).t().contiguous() if ei else torch.empty((2,0),dtype=torch.long)
    gen=torch.Generator().manual_seed(seed)
    x=torch.randn((g.number_of_nodes(),d),generator=gen)
    return GraphRecord(edge_index,x,torch.tensor(0),f"syn-n{g.number_of_nodes()}-d{d}-s{seed}")


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",default="."); ap.add_argument("--max-n",type=int,default=800); args=ap.parse_args()
    root=Path(args.root).resolve(); sys.path.insert(0,str(root/"src"))
    from epkgkn.core import FeatureSpec, build_graph_features
    out=root/"paper_outputs"; out.mkdir(exist_ok=True)
    rows=[]
    ns=[50,100,200,400,800]; ns=[n for n in ns if n<=args.max_n]
    for n in ns:
        for density in [0.01,0.05,0.1]:
            p=min(1.0,density)
            g=nx.gnp_random_graph(n,p,seed=17)
            for model,k,struct in [("HSP",0,()),("EPK",2,("degree","core","clustering"))]:
                rec=record_from_nx(g,32,seed=1)
                spec=FeatureSpec(k=k,structural=struct,cutoff=8,placement="raw" if model=="HSP" else "inside_path",normalize_graph=False,path_mode="representative")
                t=time.perf_counter(); feat=build_graph_features(rec,spec); dt=time.perf_counter()-t
                rows.append({"axis":"graph_size_density","n":n,"density":density,"feature_dim":32,"model":model,"seconds":dt,"m":g.number_of_edges(),"output_dim":feat.flatten().numel()})
    n=200; g=nx.gnp_random_graph(n,0.05,seed=17)
    for d in [8,32,128,512]:
        for model,k,struct in [("HSP",0,()),("EPK",2,("degree","core","clustering"))]:
            rec=record_from_nx(g,d,seed=2)
            spec=FeatureSpec(k=k,structural=struct,cutoff=8,placement="raw" if model=="HSP" else "inside_path",normalize_graph=False,path_mode="representative")
            t=time.perf_counter(); feat=build_graph_features(rec,spec); dt=time.perf_counter()-t
            rows.append({"axis":"feature_dim","n":n,"density":0.05,"feature_dim":d,"model":model,"seconds":dt,"m":g.number_of_edges(),"output_dim":feat.flatten().numel()})
    df=pd.DataFrame(rows); df.to_csv(out/"synthetic_scaling.csv",index=False)
    a=df[df.axis=="graph_size_density"]
    for model,mm in a.groupby("model"):
        s=mm.groupby("n").seconds.mean(); plt.plot(s.index,s.values,marker="o",label=model)
    plt.xlabel("nodes"); plt.ylabel("feature construction seconds"); plt.yscale("log"); plt.legend(); plt.tight_layout(); plt.savefig(out/"synthetic_scaling_nodes.png",dpi=220); plt.close()
    a=df[df.axis=="feature_dim"]
    for model,mm in a.groupby("model"):
        s=mm.groupby("feature_dim").seconds.mean(); plt.plot(s.index,s.values,marker="o",label=model)
    plt.xlabel("input feature dimension"); plt.ylabel("feature construction seconds"); plt.legend(); plt.tight_layout(); plt.savefig(out/"synthetic_scaling_feature_dim.png",dpi=220); plt.close()
    print(df.to_string(index=False))

if __name__=="__main__": main()
