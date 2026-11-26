#!/usr/bin/env python3
"""Search a graph6 catalogue for a strict length-to-position witness of the full default lift:
two graphs with identical full-lift length summaries at every length and unequal positional blocks.

Workers compute the exact signatures of exact.py and return SHA-256 digests of them, so the
comparison is exact up to a cryptographic hash; every reported pair is then re-verified with the
un-hashed exact values.

    python search_position_witness.py data/graph9c.g6 --workers 30
"""
from __future__ import annotations
import argparse, hashlib, json, multiprocessing as mp, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import networkx as nx
import exact as X

KEEP = ["raw", "raw+degree_multiset", "degree_length", "degree_position", "raw+global_mean_full", "full_length", "full_position"]


def work(args):
    line, rule = args
    g = nx.from_graph6_bytes(line)
    s = X.signatures(g, rule)
    return tuple(hashlib.sha256(repr(s[k]).encode()).digest()[:12] for k in KEEP)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("g6"); ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--rules", default="all,tie")
    args = ap.parse_args()
    lines = [l.strip() for l in Path(args.g6).read_bytes().splitlines() if l.strip()]
    out = {"catalogue": Path(args.g6).name, "graphs": len(lines)}
    with mp.Pool(args.workers) as pool:
        for rule in args.rules.split(","):
            t0 = time.time()
            sig = list(pool.imap(work, ((l, rule) for l in lines), chunksize=512))
            cols = {k: [s[i] for s in sig] for i, k in enumerate(KEEP)}
            npairs = lambda v: sum(c * (c - 1) // 2 for c in Counter(v).values())
            res = {"distinct": {k: len(set(v)) for k, v in cols.items()}, "colliding_pairs": {k: npairs(v) for k, v in cols.items()}}
            # the finer member of each chain refines the coarser one, so witness pairs are differences of pair counts
            assert npairs(list(zip(cols["degree_length"], cols["degree_position"]))) == res["colliding_pairs"]["degree_position"]
            assert npairs(list(zip(cols["raw+global_mean_full"], cols["full_length"]))) == res["colliding_pairs"]["full_length"]
            assert npairs(list(zip(cols["full_length"], cols["full_position"]))) == res["colliding_pairs"]["full_position"]
            res["degree_only_length_to_position_witness_pairs"] = res["colliding_pairs"]["degree_length"] - res["colliding_pairs"]["degree_position"]
            res["full_lift_global_to_length_witness_pairs"] = res["colliding_pairs"]["raw+global_mean_full"] - res["colliding_pairs"]["full_length"]
            groups = defaultdict(list)
            for i, v in enumerate(cols["full_length"]):
                groups[v].append(i)
            wit = [(a, b) for idx in groups.values() if len(idx) > 1 for x, a in enumerate(idx) for b in idx[x + 1:]
                   if cols["full_position"][a] != cols["full_position"][b]]
            res["full_lift_length_to_position_witness_pairs"] = len(wit)
            res["full_position_colliding_pairs"] = sum(c * (c - 1) // 2 for c in Counter(cols["full_position"]).values())
            verified = []
            for a, b in sorted(wit)[:20]:
                g, h = nx.from_graph6_bytes(lines[a]), nx.from_graph6_bytes(lines[b])
                sg, sh = X.signatures(g, rule), X.signatures(h, rule)
                assert sg["full_length"] == sh["full_length"] and sg["full_position"] != sh["full_position"] and not nx.is_isomorphic(g, h)
                verified.append({"indices": [a, b], "g6": [lines[a].decode(), lines[b].decode()],
                                 "edges_graph_1": sorted(map(list, g.edges())), "edges_graph_2": sorted(map(list, h.edges()))})
            res["verified_witnesses"] = verified
            res["seconds"] = time.time() - t0
            out[rule] = res
            print(rule, json.dumps({k: v for k, v in res.items() if k != "verified_witnesses"}), flush=True)
    name = Path(args.g6).stem
    (Path(__file__).resolve().parent / f"position_witness_search_{name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
