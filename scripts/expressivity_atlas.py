#!/usr/bin/env python3
"""Empirical distinguishability audit on the NetworkX graph atlas.

This is not used as a substitute for the paper's proofs. It quantifies how often
raw all-geodesic shortest-path features collide and whether inside-path signal
lifting refines those equivalence classes on all connected unlabeled graphs up
to seven vertices available in the graph atlas.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch


def rec(g, gid):
    from epkgkn.core import GraphRecord
    edges=[]
    for u,v in g.edges(): edges += [(u,v),(v,u)]
    ei=torch.tensor(edges,dtype=torch.long).t().contiguous() if edges else torch.empty((2,0),dtype=torch.long)
    return GraphRecord(ei, torch.ones((g.number_of_nodes(),1)), torch.tensor(0), gid)


def sig(t: torch.Tensor, decimals=6):
    a=np.round(t.detach().cpu().numpy().reshape(-1),decimals)
    return hashlib.sha1(a.tobytes()).hexdigest()


def pooled_degree_signature(g):
    # Stronger than mean/sum pooling: the full sorted degree multiset.
    return tuple(sorted(dict(g.degree()).values()))


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',default='.'); ap.add_argument('--min-n',type=int,default=4); ap.add_argument('--max-n',type=int,default=7); ap.add_argument('--out',default=None,help='output dir (default paper_outputs)')
    args=ap.parse_args(); root=Path(args.root).resolve(); sys.path.insert(0,str(root/'src'))
    from epkgkn.core import FeatureSpec, build_graph_features

    rows=[]; refinements=[]
    atlas=nx.graph_atlas_g()
    for n in range(args.min_n,args.max_n+1):
        graphs=[g for g in atlas if g.number_of_nodes()==n and nx.is_connected(g)]
        signatures={name:[] for name in ['raw','raw_plus_degree_multiset','inside_degree','inside_k2_struct']}
        raw_buckets=defaultdict(list)
        for i,g in enumerate(graphs):
            r=rec(g,f'atlas-n{n}:{i}')
            raw=build_graph_features(r,FeatureSpec(k=0,structural=(),cutoff=n,path_mode='all_geodesic',placement='raw',normalize_graph=False)).flatten()
            indeg=build_graph_features(r,FeatureSpec(k=0,structural=('degree',),cutoff=n,path_mode='all_geodesic',placement='inside_path',normalize_graph=False)).flatten()
            full=build_graph_features(r,FeatureSpec(k=2,structural=('degree','core','clustering'),cutoff=n,path_mode='all_geodesic',placement='inside_path',normalize_graph=False)).flatten()
            sraw=sig(raw); sdeg=sig(indeg); sfull=sig(full)
            signatures['raw'].append(sraw)
            signatures['raw_plus_degree_multiset'].append((sraw,pooled_degree_signature(g)))
            signatures['inside_degree'].append(sdeg)
            signatures['inside_k2_struct'].append(sfull)
            raw_buckets[sraw].append((sdeg,sfull,pooled_degree_signature(g)))

        for name,vals in signatures.items():
            unique=len(set(vals)); total=len(vals)
            rows.append({'n':n,'representation':name,'graphs':total,'unique_signatures':unique,'colliding_graphs':total-unique,'unique_fraction':unique/max(total,1)})
        # Count raw collision buckets that are split by each enrichment.
        colliding=[b for b in raw_buckets.values() if len(b)>1]
        refinements.append({
            'n':n,
            'raw_collision_classes':len(colliding),
            'classes_split_by_degree_multiset':sum(len({x[2] for x in b})>1 for b in colliding),
            'classes_split_by_inside_degree':sum(len({x[0] for x in b})>1 for b in colliding),
            'classes_split_by_inside_k2_struct':sum(len({x[1] for x in b})>1 for b in colliding),
        })

    out=Path(args.out).resolve() if args.out else root/'paper_outputs'; out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'expressivity_atlas.csv',index=False)
    pd.DataFrame(refinements).to_csv(out/'expressivity_refinement.csv',index=False)
    summary={'representation_table':rows,'refinement_table':refinements}
    (out/'expressivity_atlas.json').write_text(json.dumps(summary,indent=2))
    print(pd.DataFrame(rows).to_string(index=False)); print(); print(pd.DataFrame(refinements).to_string(index=False))

if __name__=='__main__': main()
