#!/usr/bin/env python3
"""Edge-case and proposition checks executed on the campaign feature builder (src/epkgkn/core.py)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import networkx as nx, numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "analysis" / "scripts"))
from epkgkn.core import FeatureSpec, GraphRecord, build_graph_features, structural_channels, enrich_node_features, path_matrices
import exact as X

MODES = ("hsp_igraph", "representative", "all_geodesic")
FULL = dict(k=2, structural=("degree", "core", "clustering"))


def rec(g, x=None):
    g = nx.convert_node_labels_to_integers(g)
    n = g.number_of_nodes()
    e = list(g.edges())
    ei = torch.tensor([[a for a, b in e] + [b for a, b in e], [b for a, b in e] + [a for a, b in e]], dtype=torch.long).reshape(2, -1)
    return GraphRecord(edge_index=ei, x=torch.ones((n, 1)) if x is None else x, y=torch.zeros(1), graph_id="t", num_nodes=n), g


def vec(f):
    return torch.cat([f.blocks[r] for r in sorted(f.blocks)]).numpy()


def main():
    rng = np.random.default_rng(0)
    done = []
    for mode in MODES:
        # singleton: one self-path, structural channels zero, propagation fixes X
        r, g = rec(nx.empty_graph(1), torch.tensor([[2.0, -1.0]]))
        f = build_graph_features(r, FeatureSpec(cutoff=4, path_mode=mode, normalize_graph=False, **FULL))
        assert f.path_counts == {1: 1, 2: 0, 3: 0, 4: 0}
        assert np.allclose(f.blocks[1].numpy(), [2, -1, 2, -1, 2, -1, 0, 0, 0]) and all(float(f.blocks[k].abs().sum()) == 0 for k in (2, 3, 4))
        # edgeless: only self-paths; max(1, max degree) and max(1, max core) avoid 0/0
        r, g = rec(nx.empty_graph(5))
        s = structural_channels(g, ("degree", "core", "clustering"))
        assert torch.isfinite(s).all() and float(s.abs().sum()) == 0
        f = build_graph_features(r, FeatureSpec(cutoff=3, path_mode=mode, normalize_graph=True, **FULL))
        assert f.path_counts == {1: 5, 2: 0, 3: 0} and np.isfinite(vec(f)).all() and abs(np.linalg.norm(vec(f)) - 1) < 1e-6
        # disconnected: unreachable pairs contribute nothing, blocks add over components (unnormalized)
        a, b = nx.cycle_graph(5), nx.path_graph(4)
        xa, xb = torch.tensor(rng.normal(size=(5, 2)), dtype=torch.float32), torch.tensor(rng.normal(size=(4, 2)), dtype=torch.float32)
        spec = FeatureSpec(cutoff=5, path_mode=mode, normalize_graph=False, k=2, structural=())
        fa, fb = build_graph_features(rec(a, xa)[0], spec), build_graph_features(rec(b, xb)[0], spec)
        fu = build_graph_features(rec(nx.disjoint_union(a, b), torch.cat([xa, xb]))[0], spec)
        assert np.allclose(vec(fu), vec(fa) + vec(fb), atol=1e-5)
        assert all(fu.path_counts[k] == fa.path_counts[k] + fb.path_counts[k] for k in fu.path_counts)
        # zero feature vectors: raw vector is exactly zero and stays zero under normalization (no NaN)
        r, g = rec(nx.petersen_graph(), torch.zeros((10, 3)))
        f = build_graph_features(r, FeatureSpec(cutoff=4, path_mode=mode, normalize_graph=True, placement="raw", k=0, structural=()))
        assert float(np.abs(vec(f)).sum()) == 0
        f = build_graph_features(r, FeatureSpec(cutoff=4, path_mode=mode, normalize_graph=True, **FULL))
        assert np.isfinite(vec(f)).all() and np.abs(vec(f)).sum() > 0  # structural channels survive
        # shared cutoffs: blocks up to c do not depend on a larger cutoff (unnormalized)
        gg = nx.gnp_random_graph(14, 0.25, seed=3)
        x = torch.tensor(rng.normal(size=(14, 2)), dtype=torch.float32)
        f3 = build_graph_features(rec(gg, x)[0], FeatureSpec(cutoff=3, path_mode=mode, normalize_graph=False, **FULL))
        f7 = build_graph_features(rec(gg, x)[0], FeatureSpec(cutoff=7, path_mode=mode, normalize_graph=False, **FULL))
        assert all(np.allclose(f3.blocks[k].numpy(), f7.blocks[k].numpy(), atol=1e-5) for k in (1, 2, 3))
        # constant evidence: every raw block equals |P_r| c 1^T; zero evidence gives zero blocks
        c = torch.tensor([[1.5, -2.0]])
        f = build_graph_features(rec(gg, c.repeat(14, 1))[0], FeatureSpec(cutoff=6, path_mode=mode, normalize_graph=False, placement="raw", k=0, structural=()))
        for k, blk in f.blocks.items():
            assert np.allclose(blk.numpy().reshape(k, 2), f.path_counts[k] * c.numpy(), atol=1e-4)
        # coordinate refinement: the raw coordinates are a fixed projection of the enriched vector (unnormalized)
        fr = build_graph_features(rec(gg, x)[0], FeatureSpec(cutoff=6, path_mode=mode, normalize_graph=False, placement="raw", k=0, structural=()))
        fe = build_graph_features(rec(gg, x)[0], FeatureSpec(cutoff=6, path_mode=mode, normalize_graph=False, **FULL))
        for k in fr.blocks:
            assert np.allclose(fe.blocks[k].numpy().reshape(k, -1)[:, :2].ravel(), fr.blocks[k].numpy(), atol=1e-5)
        # normalized recovery: N(Q N(z_F)) = N(z_X)
        zf, zx = vec(fe), vec(fr)
        q = np.concatenate([fe.blocks[k].numpy().reshape(k, -1)[:, :2].ravel() for k in sorted(fe.blocks)]) / np.linalg.norm(zf)
        assert np.allclose(q / np.linalg.norm(q), zx / np.linalg.norm(zx), atol=1e-5)
        done.append(mode)
    # reversal symmetry: exact for all geodesics, not guaranteed for one representative per ordered pair
    sym = {}
    for mode in MODES:
        ok = True
        for seed in range(40):
            gg = nx.gnp_random_graph(12, 0.3, seed=seed)
            mats, _ = path_matrices(gg, FeatureSpec(cutoff=6, path_mode=mode))
            ok &= all(torch.allclose(m, m.flip(1)) for m in mats.values())
        sym[mode] = bool(ok)
    assert sym["all_geodesic"]
    # exact module: same edge cases
    for g in (nx.empty_graph(1), nx.empty_graph(4), nx.disjoint_union(nx.cycle_graph(4), nx.empty_graph(1))):
        for rule in ("all", "tie"):
            assert X.count_matrices(g, rule) == X.count_by_enumeration(g, rule)
            X.signatures(g, rule)
    # positive semidefiniteness of the explicit kernel on a random collection (sanity check of the dot-product form)
    vs = []
    for seed in range(30):
        gg = nx.gnp_random_graph(int(rng.integers(3, 15)), 0.3, seed=seed)
        vs.append(vec(build_graph_features(rec(gg)[0], FeatureSpec(cutoff=5, path_mode="all_geodesic", normalize_graph=True, **FULL))))
    gram = np.stack(vs).astype(np.float64); gram = gram @ gram.T
    mineig = float(np.linalg.eigvalsh(gram).min())
    assert mineig > -1e-8
    out = {"modes_passing_all_edge_cases": done, "reversal_symmetric_on_40_random_graphs": sym, "gram_min_eigenvalue": mineig}
    (Path(__file__).resolve().parent / "edge_case_results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out)); print("PASS")


if __name__ == "__main__":
    main()
