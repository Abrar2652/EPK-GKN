#!/usr/bin/env python3
"""Exact catalogue study: connected graphs with 4..7 nodes (NetworkX atlas) and, optionally, all
11,117 connected graphs with 8 nodes (McKay's graph8c.g6).

For each path rule ('all' = every geodesic, 'tie' = tie-averaged) it reports
  * distinct-signature counts and collision statistics for seven representations;
  * the actual colliding pairs, and whether the pair sets are nested as the algebra predicts;
  * the smallest strict length-to-position witness for the full default lift, if one exists:
    two graphs whose full-lift length summaries agree at every length while positional blocks differ.

    python check_catalogue.py [--max-n 8] [--workers 32]
"""
from __future__ import annotations
import argparse, json, multiprocessing as mp
from pathlib import Path
import networkx as nx
import exact as X

HERE = Path(__file__).resolve().parent


def graphs_of_order(n):
    if n <= 7:
        return [nx.convert_node_labels_to_integers(g) for g in nx.graph_atlas_g() if len(g) == n and nx.is_connected(g)]
    if n == 8:
        return [nx.convert_node_labels_to_integers(g) for g in nx.read_graph6(HERE / "data" / "graph8c.g6")]
    raise ValueError(n)


def work(args):
    edges, n, rule = args
    g = nx.Graph(); g.add_nodes_from(range(n)); g.add_edges_from(edges)
    return X.signatures(g, rule)


def first_difference(g, h, rule):
    """First coordinate (length, channel, position) at which the full positional blocks differ."""
    bg = X.blocks(g, X.default_lift(g), X.count_matrices(g, rule))
    bh = X.blocks(h, X.default_lift(h), X.count_matrices(h, rule))
    for r in sorted(bg):
        for c in range(len(X.CHANNELS)):
            for j in range(r):
                if X.key(bg[r][c][j]) != X.key(bh[r][c][j]):
                    return {"length_r": r, "channel": X.CHANNELS[c], "position": j + 1,
                            "graph_1": {str(k): str(v) for k, v in bg[r][c][j].items()},
                            "graph_2": {str(k): str(v) for k, v in bh[r][c][j].items()},
                            "graph_1_float": X.to_float(bg[r][c][j]), "graph_2_float": X.to_float(bh[r][c][j]),
                            "block_graph_1": [X.to_float(x) for x in bg[r][c]], "block_graph_2": [X.to_float(x) for x in bh[r][c]]}
    return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--max-n", type=int, default=8); ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    out = {}
    with mp.Pool(args.workers) as pool:
        for rule in ("all", "tie"):
            out[rule] = {}
            for n in range(4, args.max_n + 1):
                graphs = graphs_of_order(n)
                sigs = pool.map(work, [(list(g.edges()), n, rule) for g in graphs], chunksize=16)
                cols = {k: [s[k] for s in sigs] for k in X.REPRESENTATIONS}
                stats = {k: X.collision_statistics(v) for k, v in cols.items()}
                npairs = lambda vals: X.collision_statistics(vals)["pairs"]
                joint = lambda a, b: npairs(list(zip(cols[a], cols[b])))
                # "fine refines coarse" iff every pair colliding under fine also collides under coarse,
                # i.e. pairs(fine) == pairs(fine AND coarse). Only algebraically implied chains are asserted.
                chains = [("raw", "raw+degree_multiset"), ("raw", "degree_length"), ("degree_length", "degree_position"),
                          ("raw", "raw+global_mean_full"), ("raw+global_mean_full", "full_length"), ("full_length", "full_position"),
                          ("degree_position", "full_position"), ("degree_length", "full_length")]
                nested = {f"{fine} refines {coarse}": npairs(cols[fine]) == joint(fine, coarse) for coarse, fine in chains}
                assert all(nested.values()), (rule, n, nested)
                cross = {}
                for a, b in [("raw+degree_multiset", "degree_length"), ("raw+degree_multiset", "degree_position"),
                             ("raw+global_mean_full", "degree_position"), ("raw+degree_multiset", "raw+global_mean_full")]:
                    j = joint(a, b)
                    cross[f"collide under {a}, separated by {b}"] = npairs(cols[a]) - j
                    cross[f"collide under {b}, separated by {a}"] = npairs(cols[b]) - j

                def witnesses(coarse, fine):
                    groups = {}
                    for i, v in enumerate(cols[coarse]):
                        groups.setdefault(v, []).append(i)
                    out_pairs = []
                    for idx in groups.values():
                        for x in range(len(idx)):
                            for y in range(x + 1, len(idx)):
                                if cols[fine][idx[x]] != cols[fine][idx[y]]:
                                    out_pairs.append((idx[x], idx[y]))
                    return sorted(out_pairs)
                wit = witnesses("full_length", "full_position")
                entry = {"graphs": len(graphs), "statistics": stats, "nesting": nested, "cross_pairs": cross,
                         "length_to_position_witness_pairs_full_lift": len(wit)}
                dwit = witnesses("degree_length", "degree_position")
                entry["length_to_position_witness_pairs_degree_only"] = len(dwit)
                gwit = witnesses("raw+global_mean_full", "full_length")
                entry["global_to_length_witness_pairs_full_lift"] = len(gwit)
                if gwit:
                    a, b = min(gwit, key=lambda p: (graphs[p[0]].number_of_edges() + graphs[p[1]].number_of_edges(), p))
                    entry["global_to_length_witness"] = {"catalogue_indices": [a, b], "edges_graph_1": sorted(map(list, graphs[a].edges())),
                                                         "edges_graph_2": sorted(map(list, graphs[b].edges()))}
                if wit:
                    # smallest witness: fewest edges, then catalogue order
                    a, b = min(wit, key=lambda p: (graphs[p[0]].number_of_edges() + graphs[p[1]].number_of_edges(), p))
                    g, h = graphs[a], graphs[b]
                    assert not nx.is_isomorphic(g, h)
                    entry["full_lift_witness"] = {"catalogue_indices": [a, b], "edges_graph_1": sorted(map(list, g.edges())),
                                                  "edges_graph_2": sorted(map(list, h.edges())),
                                                  "first_distinguishing_coordinate": first_difference(g, h, rule)}
                out[rule][str(n)] = entry
                print(rule, "n =", n, "graphs =", len(graphs), {k: v["distinct"] for k, v in stats.items()},
                      "| full-lift length->position witness pairs:", len(wit), "| degree-only:", len(dwit), "| full-lift global->length:", len(gwit), flush=True)
    # the paper tables need orders 4..8; a shorter run is written to a separate file
    target = HERE / ("catalogue_results.json" if args.max_n >= 8 else f"catalogue_results_upto{args.max_n}.json")
    target.write_text(json.dumps(out, indent=1))
    print("wrote", target)


if __name__ == "__main__":
    main()
