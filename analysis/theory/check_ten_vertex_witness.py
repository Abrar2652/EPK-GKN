#!/usr/bin/env python3
"""Exact certificate that position is strictly finer than length for the default lift.

Reads the pairs found by search_position_witness_fast.py on the ten-vertex catalogue, re-verifies each
listed pair with exact arithmetic under both path-counting methods (formula and explicit enumeration),
and writes the smallest pair (fewest edges) with its first distinguishing coordinate.
"""
from __future__ import annotations
import json
from pathlib import Path
import networkx as nx
import exact as X

HERE = Path(__file__).resolve().parent
src = json.loads((HERE / "position_witness_fast_graph10c.json").read_text())
out = {}
for rule in ("all", "tie"):
    if rule not in src:
        continue
    pairs = src[rule]["witnesses"]
    out[rule] = {"pairs_found": src[rule]["full_lift_length_to_position_witness_pairs"], "pairs_verified_here": 0}
    best = None
    for w in pairs:
        g, h = (nx.from_graph6_bytes(s.encode()) for s in w["g6"])
        assert not nx.is_isomorphic(g, h)
        for gg in (g, h):
            assert X.count_matrices(gg, rule) == X.count_by_enumeration(gg, rule)
        sg, sh = X.signatures(g, rule), X.signatures(h, rule)
        assert sg["full_length"] == sh["full_length"] and sg["full_position"] != sh["full_position"]
        assert sg["raw"] == sh["raw"] and sg["raw+global_mean_full"] == sh["raw+global_mean_full"]
        out[rule]["pairs_verified_here"] += 1
        key = (g.number_of_edges() + h.number_of_edges(), w["g6"])
        if best is None or key < best[0]:
            best = (key, g, h, w)
    if best:
        _, g, h, w = best
        bg = X.blocks(g, X.default_lift(g), X.count_matrices(g, rule)); bh = X.blocks(h, X.default_lift(h), X.count_matrices(h, rule))
        diffs = []
        for r in sorted(bg):
            for c in range(len(X.CHANNELS)):
                if [X.key(x) for x in bg[r][c]] != [X.key(x) for x in bh[r][c]]:
                    diffs.append({"length_r": r, "channel": X.CHANNELS[c],
                                  "block_graph_1": [{str(k): str(v) for k, v in x.items()} for x in bg[r][c]],
                                  "block_graph_2": [{str(k): str(v) for k, v in x.items()} for x in bh[r][c]],
                                  "float_graph_1": [X.to_float(x) for x in bg[r][c]], "float_graph_2": [X.to_float(x) for x in bh[r][c]]})
        out[rule]["certificate"] = {"g6": w["g6"], "edges_graph_1": sorted(map(list, g.edges())), "edges_graph_2": sorted(map(list, h.edges())),
                                    "degree_sequences": [sorted(d for _, d in g.degree()), sorted(d for _, d in h.degree())],
                                    "differing_blocks": diffs,
                                    "degree_only_position_equal": sg["degree_position"] == sh["degree_position"] if False else X.signatures(g, rule)["degree_position"] == X.signatures(h, rule)["degree_position"]}
        print(rule, "certificate", w["g6"], "edges", g.number_of_edges(), h.number_of_edges(), "differing (length, channel):", [(d["length_r"], d["channel"]) for d in diffs])
        for d in diffs[:3]:
            print("   r =", d["length_r"], d["channel"], d["float_graph_1"], "vs", d["float_graph_2"])
(HERE / "ten_vertex_witness.json").write_text(json.dumps(out, indent=1))
print("PASS", {k: (v["pairs_found"], v["pairs_verified_here"]) for k, v in out.items()})
