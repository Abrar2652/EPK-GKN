#!/usr/bin/env python3
"""Find a small graph-pair witness where inside-path degree placement separates graphs
that collide under raw constant shortest-path features plus globally pooled degree evidence.

This is a computational sanity check for the placement-separation proposition; it is not a proof.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import networkx as nx
import numpy as np
import torch


def rec(g, gid):
    from epkgkn.core import GraphRecord
    edges=[]
    for u,v in g.edges(): edges += [(u,v),(v,u)]
    ei=torch.tensor(edges,dtype=torch.long).t() if edges else torch.empty((2,0),dtype=torch.long)
    return GraphRecord(ei,torch.ones((g.number_of_nodes(),1)),torch.tensor(0),gid)


def key(t, decimals=6):
    return tuple(np.round(t.detach().cpu().numpy().reshape(-1),decimals))


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",default="."); ap.add_argument("--n",type=int,default=6); args=ap.parse_args()
    root=Path(args.root).resolve(); sys.path.insert(0,str(root/"src"))
    from epkgkn.core import FeatureSpec, build_graph_features
    graphs=[g for g in nx.graph_atlas_g() if g.number_of_nodes()==args.n and nx.is_connected(g)]
    buckets={}
    for i,g in enumerate(graphs):
        r=rec(g,f"atlas:{i}")
        raw=build_graph_features(r,FeatureSpec(k=0,structural=(),cutoff=args.n,path_mode="all_geodesic",placement="raw",normalize_graph=False))
        # Global degree evidence: sorted degree multiset is stronger than mean/sum pooling, so a collision here is a strong control.
        deg=tuple(sorted(dict(g.degree()).values()))
        k0=(key(raw.flatten()),deg)
        inside=build_graph_features(r,FeatureSpec(k=0,structural=("degree",),cutoff=args.n,path_mode="all_geodesic",placement="inside_path",normalize_graph=False))
        ik=key(inside.flatten())
        for j,prev_ik,prev_g in buckets.get(k0,[]):
            if ik!=prev_ik and not nx.is_isomorphic(g,prev_g):
                result={
                    "n":args.n,
                    "graph1_edges":sorted([list(e) for e in prev_g.edges()]),
                    "graph2_edges":sorted([list(e) for e in g.edges()]),
                    "degree_sequence":list(deg),
                    "raw_feature_equal":True,
                    "global_degree_multiset_equal":True,
                    "inside_path_degree_equal":False,
                }
                out=root/"paper_outputs"/"placement_witness.json"; out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(result,indent=2))
                print(json.dumps(result,indent=2)); return
        buckets.setdefault(k0,[]).append((i,ik,g.copy()))
    raise SystemExit("No witness found at requested n; try --n 7 (graph atlas only covers <=7 nodes).")

if __name__=="__main__": main()
