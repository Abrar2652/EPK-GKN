#!/usr/bin/env python3
"""Exact verification of the graph-pair certificates (six- and seven-node pairs, the C5 pair),
of the default lift on the same graphs, and of the Shrikhande / 4x4 rook collision.

    python check_witnesses.py        # writes witness_results.json, exits non-zero on any failed claim
"""
from __future__ import annotations
import json, random
from fractions import Fraction as Q
from pathlib import Path
import networkx as nx
import exact as X

HERE = Path(__file__).resolve().parent
PAIRS = {
    "six": ([(0, 1), (0, 4), (0, 5), (1, 2), (2, 3), (2, 5), (3, 4), (3, 5), (4, 5)],
            [(0, 1), (0, 3), (0, 4), (0, 5), (1, 2), (1, 5), (2, 3), (2, 5), (3, 4)]),
    "seven": ([(0, 1), (0, 3), (0, 4), (0, 5), (1, 2), (1, 5), (2, 3), (2, 5), (3, 4), (3, 6)],
              [(0, 1), (0, 3), (0, 4), (0, 5), (1, 2), (1, 5), (2, 3), (2, 5), (2, 6), (3, 4)]),
}


def graph(n, edges):
    g = nx.Graph(); g.add_nodes_from(range(n)); g.add_edges_from(edges); return g


def degree_blocks(g, rule="all"):
    mats = X.count_matrices(g, rule)
    deg = X.degree_channel(g)
    raw = {r: tuple(sum(m[v][j] for v in g) for j in range(r)) for r, m in mats.items()}
    db = {r: tuple(sum((deg[v] * m[v][j] for v in g), Q(0)) for j in range(r)) for r, m in mats.items()}
    return raw, db


def fr(x):
    return str(Q(x))


def main():
    rng = random.Random(0)
    out = {}
    for name, (e1, e2) in PAIRS.items():
        n = 6 if name == "six" else 7
        gs = [graph(n, e1), graph(n, e2)]
        assert not nx.is_isomorphic(*gs)
        ms = [sorted(d for _, d in g.degree()) for g in gs]
        assert ms[0] == ms[1]
        res = {"edges": [e1, e2], "degree_multiset": ms[0]}
        for rule in ("all", "tie"):
            feats = []
            for g in gs:
                m = X.count_matrices(g, rule)
                assert m == X.count_by_enumeration(g, rule), "formula and enumeration disagree"
                f = degree_blocks(g, rule); feats.append(f)
                for _ in range(25):  # relabeling invariance of the exact blocks
                    perm = list(range(n)); rng.shuffle(perm)
                    assert f == degree_blocks(nx.relabel_nodes(g, dict(enumerate(perm))), rule)
                for r, b in f[1].items():  # reversal symmetry
                    assert b == b[::-1]
            raw_equal = feats[0][0] == feats[1][0]
            a, b = feats[0][1], feats[1][1]
            len_equal = all(sum(a[r]) == sum(b[r]) for r in a)
            res[rule] = {"raw_blocks_equal": raw_equal, "degree_length_sums_equal": len_equal, "degree_position_blocks_equal": a == b,
                         "raw_blocks": {r: [fr(x) for x in v] for r, v in feats[0][0].items() if any(v)},
                         "raw_blocks_graph_2": {r: [fr(x) for x in v] for r, v in feats[1][0].items() if any(v)},
                         "degree_blocks_graph_1": {r: [fr(x) for x in v] for r, v in a.items() if any(v)},
                         "degree_blocks_graph_2": {r: [fr(x) for x in v] for r, v in b.items() if any(v)}}
            if rule == "all":
                assert raw_equal
                if name == "six":
                    assert feats[0][0][1] == (6,) and feats[0][0][2] == (18, 18) and feats[0][0][3] == (20, 20, 20)
                    assert a[1] == (Q(9, 2),) == b[1] and a[2] == (14, 14) == b[2]
                    assert a[3] == (Q(29, 2), 16, Q(29, 2)) and b[3] == (15, 17, 15)
                    assert sum(a[3]) == 45 and sum(b[3]) == 47 and not len_equal
                else:
                    assert feats[0][0][1] == (7,) and feats[0][0][2] == (20, 20) and feats[0][0][3] == (26, 26, 26) and feats[0][0][4] == (8, 8, 8, 8)
                    assert a[1] == (5,) == b[1] and a[2] == (16, 16) == b[2] and a[3] == (19, 24, 19) == b[3]
                    assert a[4] == (4, Q(15, 2), Q(15, 2), 4) and b[4] == (Q(9, 2), 7, 7, Q(9, 2))
                    assert sum(a[4]) == sum(b[4]) == 23 and len_equal and a != b
                # separation survives graph-level L2 normalization: equal nonzero raw blocks force scale one
                assert any(x for v in feats[0][0].values() for x in v) and a != b
        # the actual default lift on the same graphs (all geodesics)
        sig = [X.signatures(g, "all") for g in gs]
        res["default_lift_all_geodesics"] = {k: sig[0][k] == sig[1][k] for k in X.REPRESENTATIONS}
        lifts = [X.default_lift(g) for g in gs]
        means = []
        for g, lift in zip(gs, lifts):
            acc = {}
            for v in g:
                acc = X.add(acc, lift[v][1])
            means.append(X.scale(acc, Q(1, n)))
        iv = [X.interval(m) for m in means]
        res["mean_first_propagated_channel"] = {
            "graph_1": {"exact": {str(k): str(v) for k, v in sorted(means[0].items())}, "enclosure": [str(iv[0].a), str(iv[0].b)], "float": X.to_float(means[0])},
            "graph_2": {"exact": {str(k): str(v) for k, v in sorted(means[1].items())}, "enclosure": [str(iv[1].a), str(iv[1].b)], "float": X.to_float(means[1])},
            "exactly_unequal": X.key(means[0]) != X.key(means[1]), "enclosures_disjoint": bool(iv[0].b < iv[1].a or iv[1].b < iv[0].a)}
        if name == "seven":
            m = res["mean_first_propagated_channel"]
            assert abs(m["graph_1"]["float"] - 0.9843178873) < 5e-11 and abs(m["graph_2"]["float"] - 0.9846883553) < 5e-11
            assert m["exactly_unequal"] and m["enclosures_disjoint"]
            assert not res["default_lift_all_geodesics"]["raw+global_mean_full"]  # global pooling of the full lift separates the pair
            # which geodesics of four vertices exist, and what do endpoints / interior vertices contribute?
            detail = []
            for g in gs:
                deg = X.degree_channel(g)
                paths = [p for s in g for t in g if s != t for p in nx.all_shortest_paths(g, s, t) if len(p) == 4]
                detail.append({"paths": paths, "endpoint_sum_per_position": fr(sum(deg[p[0]] for p in paths)),
                               "interior_sum_per_position": fr(sum(deg[p[1]] for p in paths)),
                               "degrees": {v: g.degree(v) for v in g}})
            res["length_four_detail"] = detail
        out[name] = res

    # C5 versus the 'bull-like' five-node graph: raw blocks equal, degree blocks differ, degree multisets differ
    c5, h5 = nx.cycle_graph(5), graph(5, [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2)])
    r1, d1 = degree_blocks(c5); r2, d2 = degree_blocks(h5)
    assert r1 == r2 and r1[1] == (5,) and r1[2] == (10, 10) and r1[3] == (10, 10, 10)
    assert d1[2] == (10, 10) and d2[2] == (Q(13, 2), Q(13, 2))
    assert sorted(d for _, d in c5.degree()) != sorted(d for _, d in h5.degree())
    out["five"] = {"raw_blocks": {r: list(map(fr, v)) for r, v in r1.items() if any(v)}, "degree_edge_block_C5": list(map(fr, d1[2])),
                   "degree_edge_block_H": list(map(fr, d2[2]))}

    # Upper limit: Shrikhande graph versus the 4x4 rook graph, both strongly regular (16, 6, 2, 2)
    rook = nx.Graph()
    cells = [(i, j) for i in range(4) for j in range(4)]
    rook.add_nodes_from(cells)
    rook.add_edges_from((a, b) for a in cells for b in cells if a < b and (a[0] == b[0] or a[1] == b[1]))
    shr = nx.Graph(); shr.add_nodes_from(cells)
    steps = [(1, 0), (0, 1), (1, 1), (3, 0), (0, 3), (3, 3)]
    shr.add_edges_from((a, ((a[0] + dx) % 4, (a[1] + dy) % 4)) for a in cells for dx, dy in steps)
    rook, shr = nx.convert_node_labels_to_integers(rook), nx.convert_node_labels_to_integers(shr)
    assert not nx.is_isomorphic(rook, shr)
    srg = {}
    for nm, g in (("rook_4x4", rook), ("shrikhande", shr)):
        assert g.number_of_nodes() == 16 and all(d == 6 for _, d in g.degree())
        for u in g:
            for v in g:
                if u < v:
                    assert len(set(g[u]) & set(g[v])) == 2  # lambda = mu = 2
        lift = X.default_lift(g, k=4)
        rows = {tuple(X.key(c) for c in lift[v]) for v in g}
        assert len(rows) == 1, "lift is not constant"
        mats = X.count_matrices(g, "all")
        totals = {r: sum(m[v][0] for v in g) for r, m in mats.items() if any(any(row) for row in m.values())}
        assert totals == {1: 16, 2: 96, 3: 288}, totals
        srg[nm] = {"lift_row": [{str(k): str(v) for k, v in c.items()} for c in lift[0]], "geodesic_totals": totals,
                   "signature": X.signatures(g, "all")["full_position"], "signature_tie": X.signatures(g, "tie")["full_position"]}
    assert srg["rook_4x4"]["lift_row"] == srg["shrikhande"]["lift_row"]
    assert srg["rook_4x4"]["signature"] == srg["shrikhande"]["signature"] and srg["rook_4x4"]["signature_tie"] == srg["shrikhande"]["signature_tie"]
    out["srg_16_6_2_2"] = {"lift_row_propagation_orders_0_to_4_then_degree_core_clustering": srg["rook_4x4"]["lift_row"],
                           "geodesic_totals_by_vertex_length": srg["rook_4x4"]["geodesic_totals"], "full_positional_signatures_equal": True,
                           "non_isomorphic": True}
    (HERE / "witness_results.json").write_text(json.dumps(out, indent=1, default=str))
    s = out["seven"]
    print("six-node pair  : raw equal, degree multiset equal, degree length sums 45 vs 47  [all geodesics]")
    print("seven-node pair: raw equal, degree multiset equal, all degree length sums equal, b_4 = (4,15/2,15/2,4) vs (9/2,7,7,9/2)")
    print("  default lift on the seven-node pair, equal?", s["default_lift_all_geodesics"])
    print("  mean of first propagated channel:", s["mean_first_propagated_channel"]["graph_1"]["float"], s["mean_first_propagated_channel"]["graph_2"]["float"],
          "| exact:", s["mean_first_propagated_channel"]["graph_1"]["exact"], "vs", s["mean_first_propagated_channel"]["graph_2"]["exact"])
    print("  length-four detail:", json.dumps(s["length_four_detail"]))
    for nm in ("six", "seven"):
        print(f"  {nm} under tie-averaged rule:", {k: v for k, v in out[nm]["tie"].items() if k.endswith("equal")})
    print("SRG(16,6,2,2): lift row", out["srg_16_6_2_2"]["lift_row_propagation_orders_0_to_4_then_degree_core_clustering"], "totals", srg["rook_4x4"]["geodesic_totals"])
    print("PASS")


if __name__ == "__main__":
    main()
