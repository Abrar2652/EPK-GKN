#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import networkx as nx
import numpy as np
import torch


def to_rec(g,gid):
    from epkgkn.core import GraphRecord
    edges=[]
    for u,v in g.edges(): edges += [(u,v),(v,u)]
    ei=torch.tensor(edges,dtype=torch.long).t() if edges else torch.empty((2,0),dtype=torch.long)
    x=torch.tensor([[float(i%3),1.0] for i in range(g.number_of_nodes())])
    return GraphRecord(ei,x,torch.tensor(0),gid)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",default="."); args=ap.parse_args()
    root=Path(args.root).resolve(); sys.path.insert(0,str(root/"src"))
    from epkgkn.core import FeatureSpec, build_graph_features
    g=nx.gnp_random_graph(10,0.3,seed=7)
    perm=np.random.default_rng(7).permutation(10); mapping={i:int(perm[i]) for i in range(10)}
    gp=nx.relabel_nodes(g,mapping)
    # Relabel x consistently: feature of old node i moves to new node perm[i].
    r1=to_rec(g,"g")
    edges=[]
    for u,v in gp.edges(): edges += [(u,v),(v,u)]
    ei=torch.tensor(edges,dtype=torch.long).t()
    xp=torch.zeros_like(r1.x)
    for old,new in mapping.items(): xp[new]=r1.x[old]
    from epkgkn.core import GraphRecord
    r2=GraphRecord(ei,xp,torch.tensor(0),"gp")
    spec=FeatureSpec(k=2,structural=("degree","core","clustering"),cutoff=8,path_mode="all_geodesic",placement="inside_path",normalize_graph=False)
    f1=build_graph_features(r1,spec).flatten(); f2=build_graph_features(r2,spec).flatten()
    diff=float((f1-f2).abs().max())
    result={"all_geodesic_relabel_max_abs_diff":diff,"passed":diff<1e-4}
    out=root/"paper_outputs"/"invariance_check.json"; out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    if not result["passed"]: raise SystemExit(1)

if __name__=="__main__": main()
