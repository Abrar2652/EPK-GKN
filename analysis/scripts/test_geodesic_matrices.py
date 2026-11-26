"""Validate the tie-averaged / all-geodesic position matrices against brute-force enumeration
and against the campaign's all_geodesic_path_matrices, including edge cases."""
import itertools, random, sys
import numpy as np, networkx as nx
from revlib import geodesic_matrices
from epkgkn.core import all_geodesic_path_matrices

def brute(g, cutoff, weight):
    n = g.number_of_nodes()
    mats = {r: np.zeros((n, r)) for r in range(1, cutoff + 1)}
    for s in g:
        for t in g:
            if not nx.has_path(g, s, t):
                continue
            paths = list(nx.all_shortest_paths(g, s, t))
            r = len(paths[0])
            if r > cutoff:
                continue
            w = 1.0 / len(paths) if weight == "tie" else 1.0
            for p in paths:
                for j, v in enumerate(p):
                    mats[r][v, j] += w
    return mats

rng = random.Random(0); checked = 0
cases = [nx.empty_graph(1), nx.empty_graph(4), nx.path_graph(6), nx.cycle_graph(6), nx.complete_graph(5),
         nx.disjoint_union(nx.cycle_graph(4), nx.path_graph(3)), nx.petersen_graph(), nx.grid_2d_graph(3, 4)]
for _ in range(150):
    n = rng.randint(2, 14); cases.append(nx.gnp_random_graph(n, rng.uniform(0.1, 0.7), seed=rng.randint(0, 10**6)))
for g in cases:
    g = nx.convert_node_labels_to_integers(g)
    n = g.number_of_nodes()
    for cutoff in (3, 6, n + 1):
        for weight in ("tie", "all"):
            m, counts, tie_pairs, pairs = geodesic_matrices(n, list(g.edges()), cutoff, weight)
            b = brute(g, cutoff, weight)
            for r in range(1, cutoff + 1):
                assert np.allclose(m[r], b[r], atol=1e-9), (n, cutoff, weight, r)
                # every retained path occupies each position once: column sums equal the block total
                assert np.allclose(m[r].sum(axis=0), counts[r]), (n, cutoff, weight, r)
                # reversal symmetry on undirected graphs
                assert np.allclose(m[r], m[r][:, ::-1]), "reversal"
            if weight == "all":
                ref, _ = all_geodesic_path_matrices(g, cutoff)
                for r in range(1, cutoff + 1):
                    assert np.allclose(m[r], ref[r].numpy(), atol=1e-4)
            checked += 1
    # relabeling invariance of the tie-averaged matrices
    perm = list(range(n)); rng.shuffle(perm)
    h = nx.relabel_nodes(g, dict(enumerate(perm)))
    m1, *_ = geodesic_matrices(n, list(g.edges()), 6, "tie"); m2, *_ = geodesic_matrices(n, list(h.edges()), 6, "tie")
    for r in m1:
        assert np.allclose(m1[r], m2[r][perm], atol=1e-9)
print(f"PASS: {checked} (graph, cutoff, weight) cases match brute-force enumeration; reversal symmetry, column-sum identity and relabeling invariance hold.")
