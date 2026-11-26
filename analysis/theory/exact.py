"""Exact arithmetic for shortest-path signal blocks on small graphs.

All quantities are exact. Rational channels (degree, core, clustering) use ``Fraction``.
Propagated channels live in the Q-span of square roots of square-free integers and are stored as
``{square-free radicand: Fraction}``. Square roots of distinct square-free integers are linearly
independent over Q, so two such values are equal iff their coefficient dictionaries are equal.

Conventions (identical to the manuscript):
  * ordered shortest paths, self-paths at r = 1, unreachable pairs contribute nothing;
  * path rule 'all': every geodesic counts one;  'tie': a geodesic from s to t counts 1/sigma(s,t);
  * default lift F = [1, A1, A^2 1, deg/max(1,maxdeg), core/max(1,maxcore), clustering] for constant-one
    raw evidence, with A = D~^{-1/2}(A+I)D~^{-1/2};
  * no graph-level normalization unless stated.
"""
from __future__ import annotations

from collections import Counter, deque
from fractions import Fraction as Q
from math import gcd, isqrt

import networkx as nx

# ---------------------------------------------------------------- radical arithmetic
def rat(x):
    q = Q(x)
    return {1: q} if q else {}


def add(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, Q(0)) + v
        if not out[k]:
            del out[k]
    return out


def scale(a, c):
    c = Q(c)
    return {k: v * c for k, v in a.items()} if c else {}


def squarefree_split(n):
    """n = a^2 * b with b square-free."""
    a, b, p = 1, n, 2
    while p * p <= b:
        while b % (p * p) == 0:
            b //= p * p
            a *= p
        p += 1
    return a, b


def mul(a, b):
    out = {}
    for r, x in a.items():
        for s, y in b.items():
            g = gcd(r, s)
            t = (r // g) * (s // g)  # sqrt(r)sqrt(s) = g sqrt(t), t square-free
            out[t] = out.get(t, Q(0)) + x * y * g
    return {k: v for k, v in out.items() if v}


def inv_sqrt(n):
    a, b = squarefree_split(n)
    return {b: Q(1, a * b)}  # 1/sqrt(a^2 b) = sqrt(b)/(a b)


def key(a):
    return tuple(sorted((k, v.numerator, v.denominator) for k, v in a.items() if v))


def to_float(a):
    return sum(float(v) * k ** 0.5 for k, v in a.items())


def interval(a, digits=40):
    """Certified enclosure of a radical value using mpmath interval arithmetic."""
    from mpmath import iv
    iv.dps = digits
    tot = iv.mpf(0)
    for k, v in a.items():
        tot += iv.mpf(v.numerator) / iv.mpf(v.denominator) * iv.sqrt(iv.mpf(k))
    return tot


# ---------------------------------------------------------------- path-position counts
def bfs_counts(g):
    dist, sigma = {}, {}
    for s in g:
        ds, ss = {s: 0}, {s: 1}
        queue = deque([s])
        while queue:
            u = queue.popleft()
            for v in g[u]:
                if v not in ds:
                    ds[v] = ds[u] + 1
                    ss[v] = 0
                    queue.append(v)
                if ds[v] == ds[u] + 1:
                    ss[v] += ss[u]
        dist[s], sigma[s] = ds, ss
    return dist, sigma


def count_matrices(g, rule="all", cutoff=None):
    """M_r[v][j] by the distance-and-path-count formula. Entries are int ('all') or Fraction ('tie')."""
    dist, sigma = bfs_counts(g)
    n = len(g)
    top = n if cutoff is None else cutoff
    mats = {r: {v: [0] * r for v in g} for r in range(1, top + 1)}
    for s in g:
        for t, length in dist[s].items():
            r = length + 1
            if r > top:
                continue
            for v, j in dist[s].items():
                if j <= length and dist[v].get(t) == length - j:
                    w = sigma[s][v] * sigma[v][t]
                    mats[r][v][j] += w if rule == "all" else Q(w, sigma[s][t])
    return mats


def count_by_enumeration(g, rule="all", cutoff=None):
    """Independent construction: enumerate every shortest path explicitly."""
    n = len(g)
    top = n if cutoff is None else cutoff
    mats = {r: {v: [0] * r for v in g} for r in range(1, top + 1)}
    for s in g:
        for t in g:
            if not nx.has_path(g, s, t):
                continue
            paths = list(nx.all_shortest_paths(g, s, t))
            if len(paths[0]) > top:
                continue
            w = 1 if rule == "all" else Q(1, len(paths))
            for path in paths:
                for j, v in enumerate(path):
                    mats[len(path)][v][j] += w
    return mats


# ---------------------------------------------------------------- lifts
def degree_channel(g):
    mx = max(1, max((d for _, d in g.degree()), default=0))
    return {v: Q(g.degree(v), mx) for v in g}


def default_lift(g, k=2):
    """Channels of the default lift for constant-one evidence, as radical dictionaries per node."""
    dplus = {v: g.degree(v) + 1 for v in g}
    ah = {v: {u: inv_sqrt(dplus[v] * dplus[u]) for u in [v] + list(g[v])} for v in g}
    props = [{v: rat(1) for v in g}]
    for _ in range(k):
        prev, cur = props[-1], {}
        for v in g:
            acc = {}
            for u, c in ah[v].items():
                acc = add(acc, mul(c, prev[u]))
            cur[v] = acc
        props.append(cur)
    deg = degree_channel(g)
    core = nx.core_number(g) if g.number_of_edges() else {v: 0 for v in g}
    cm = max(1, max(core.values(), default=0))
    tri = nx.triangles(g)
    lift = {}
    for v in g:
        d = g.degree(v)
        clus = Q(2 * tri[v], d * (d - 1)) if d > 1 else Q(0)
        lift[v] = props + []  # placeholder to keep order explicit below
        lift[v] = [p[v] for p in props] + [rat(deg[v]), rat(Q(core[v], cm)), rat(clus)]
    return lift


CHANNELS = ["one", "A1", "A2_1", "degree", "core", "clustering"]


def blocks(g, lift, mats):
    """B_r[c][j] = sum_v lift[v][c] * M_r[v][j] as radical dictionaries."""
    q = len(next(iter(lift.values()))) if lift else 0
    out = {}
    for r, mat in sorted(mats.items()):
        b = [[{} for _ in range(r)] for _ in range(q)]
        for v in g:
            for j in range(r):
                w = mat[v][j]
                if w:
                    for c in range(q):
                        b[c][j] = add(b[c][j], scale(lift[v][c], w))
        out[r] = b
    return out


def signatures(g, rule="all", cutoff=None):
    """Hashable exact signatures of the representations compared in the catalogue study."""
    mats = count_matrices(g, rule, cutoff)
    lift = default_lift(g)
    b = blocks(g, lift, mats)
    n = len(g)
    c_one, c_deg = 0, 3
    raw = tuple(key(x) for r in sorted(b) for x in b[r][c_one])
    deg_pos = tuple(key(x) for r in sorted(b) for x in b[r][c_deg])

    def lsum(row):
        acc = {}
        for x in row:
            acc = add(acc, x)
        return acc
    deg_len = tuple(key(lsum(b[r][c_deg])) for r in sorted(b))
    full_pos = tuple(key(x) for r in sorted(b) for row in b[r] for x in row)
    full_len = tuple(key(lsum(row)) for r in sorted(b) for row in b[r])
    gmean = []
    for c in range(len(CHANNELS)):
        acc = {}
        for v in g:
            acc = add(acc, lift[v][c])
        gmean.append(key(scale(acc, Q(1, n))))
    return {
        "raw": raw,
        "raw+degree_multiset": (raw, tuple(sorted(d for _, d in g.degree()))),
        "degree_length": (raw, deg_len),
        "degree_position": (raw, deg_pos),
        "raw+global_mean_full": (raw, tuple(gmean)),
        "full_length": full_len,
        "full_position": full_pos,
    }


REPRESENTATIONS = ["raw", "raw+degree_multiset", "degree_length", "degree_position",
                   "raw+global_mean_full", "full_length", "full_position"]


def collision_statistics(values):
    sizes = Counter(values).values()
    return {"distinct": len(sizes), "excess": sum(sizes) - len(sizes),
            "graphs_involved": sum(s for s in sizes if s > 1), "pairs": sum(s * (s - 1) // 2 for s in sizes)}


def colliding_pairs(values):
    groups = {}
    for i, v in enumerate(values):
        groups.setdefault(v, []).append(i)
    pairs = set()
    for idx in groups.values():
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                pairs.add((idx[a], idx[b]))
    return pairs
