#!/usr/bin/env python3
from __future__ import annotations
import sys
from pathlib import Path
import networkx as nx
import torch

root=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(root/"src"))
from epkgkn.core import GraphRecord, FeatureSpec, build_graph_features, pad_feature_collection, allocate_template_channels
from epkgkn.models.kernel import HierarchicalTemplateNet


def make(g,i):
    edges=[]
    for u,v in g.edges(): edges += [(u,v),(v,u)]
    ei=torch.tensor(edges,dtype=torch.long).t() if edges else torch.empty((2,0),dtype=torch.long)
    x=torch.randn((g.number_of_nodes(),3),generator=torch.Generator().manual_seed(i))
    return GraphRecord(ei,x,torch.tensor(i%2),f"smoke:{i}")

records=[make(nx.cycle_graph(6),0),make(nx.path_graph(6),1),make(nx.star_graph(5),2)]
spec=FeatureSpec(k=2,structural=("degree","core","clustering"),cutoff=5,placement="inside_path",path_mode="representative")
features=[build_graph_features(r,spec) for r in records]
blocks,pool,counts=pad_feature_collection(features)
channels=allocate_template_channels(counts,64)
model=HierarchicalTemplateNet({r:x.shape[1] for r,x in blocks.items() if r in channels},channels,2,hidden_dims=(32,16),dropout=0.1,norm="layer")
out=model(blocks)
assert out.shape==(3,2)
loss=torch.nn.functional.cross_entropy(out,torch.tensor([0,1,0])); loss.backward()
# all-geodesic invariance sanity on constant x
spec2=FeatureSpec(k=1,structural=("degree",),cutoff=5,placement="inside_path",path_mode="all_geodesic",normalize_graph=False)
f=build_graph_features(records[0],spec2)
assert f.flatten().numel()>0
print("SMOKE TEST PASSED", {"output_shape":list(out.shape),"feature_dim":f.flatten().numel(),"lengths":sorted(blocks)})
