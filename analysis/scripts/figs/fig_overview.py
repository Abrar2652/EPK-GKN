#!/usr/bin/env python3
"""Schematic of the pipeline, computed on a real graph (the first graph of the seven-vertex certificate pair,
constant-one evidence, all-geodesic rule): enrichment channels, position counts, blocks and the three pooling levels
are the actual values for that graph, not illustrations.
Data: analysis/theory/witness_results.json, entry seven/edges[0]."""
import json
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle, Polygon
import figstyle as S

P = S.PALETTE
BLUES = LinearSegmentedColormap.from_list("b", ["#FFFFFF", P["blue_secondary"], P["blue_main"]])
GREENS = LinearSegmentedColormap.from_list("g", ["#FFFFFF", P["green_3"], "#3E8F45"])
GRAYS = LinearSegmentedColormap.from_list("n", ["#FFFFFF", P["neutral"], P["gray_dark"]])
W, H = 13.0, 7.2


def compute(edges):
    G = nx.Graph(); G.add_edges_from(edges); n = G.number_of_nodes(); nodes = sorted(G)
    A = nx.to_numpy_array(G, nodelist=nodes); At = A + np.eye(n); d = At.sum(1)
    Ah = At / np.sqrt(np.outer(d, d))
    X = np.ones((n, 1))
    deg = A.sum(1); core = np.array([nx.core_number(G)[v] for v in nodes], float)
    clu = np.array([nx.clustering(G, v) if G.degree(v) >= 2 else 0.0 for v in nodes])
    F = np.column_stack([X, Ah @ X, Ah @ Ah @ X, deg / max(1, deg.max()), core / max(1, core.max()), clu])
    paths = [[v] for v in nodes]
    for s in nodes:
        for t in nodes:
            if s != t:
                paths += [list(p) for p in nx.all_shortest_paths(G, s, t)]
    R = max(len(p) for p in paths)
    M = {r: np.zeros((n, r)) for r in range(1, R + 1)}
    for p in paths:
        for j, v in enumerate(p):
            M[len(p)][v, j] += 1
    return G, F, M, paths


def draw_graph(ax, G, pos, cx, cy, sc, colors, rn, lw=2.2, text=None, hl_edges=(), fs=None, ring=None):
    xy = {v: (cx + sc * pos[v][0], cy + sc * pos[v][1]) for v in G}
    for u, v in G.edges():
        on = (u, v) in hl_edges or (v, u) in hl_edges
        ax.plot(*zip(xy[u], xy[v]), color=P["highlight"] if on else "black", lw=lw * (2.6 if on else 1), zorder=2,
                solid_capstyle="round", path_effects=S.outlined(lw * 2.6, 2.6) if on else None)
    for v in G:
        ax.add_patch(Circle(xy[v], rn, facecolor=colors[v], edgecolor="black", lw=lw * (1.5 if ring and v in ring else 1), zorder=3))
        if text and v in text:
            ax.text(*xy[v], text[v], ha="center", va="center", fontsize=fs or S.FS - 4, zorder=4, fontweight="bold")
    return xy


def heat(ax, B, x0, y0, c, cmaps, vmax):
    """B: rows = channels (top row first), columns = positions. Cell side c; lower-left corner (x0, y0)."""
    q, r = B.shape
    for i in range(q):
        for j in range(r):
            ax.add_patch(Rectangle((x0 + j * c, y0 + (q - 1 - i) * c), c, c, facecolor=cmaps[i](min(1.0, B[i, j] / vmax[i])),
                                   edgecolor="black", lw=1.4, zorder=3))
    return x0 + r * c


def arrow(ax, a, b, lw=3.0, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=26, lw=lw, color="black", zorder=5,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def main():
    a = S.cli(__doc__); S.apply()
    edges = json.loads((S.REV / "theory" / "witness_results.json").read_text())["seven"]["edges"][0]
    G, F, M, paths = compute(edges)
    n, q = F.shape
    pos = nx.kamada_kawai_layout(G); pts = np.array([pos[v] for v in sorted(G)])
    pts = (pts - pts.mean(0)) / np.abs(pts - pts.mean(0)).max(); pos = {v: pts[i] for i, v in enumerate(sorted(G))}
    cm = [GRAYS, BLUES, BLUES, GREENS, GREENS, GREENS]
    names = ["$X$", r"$\hat{A}X$", r"$\hat{A}^2X$", "degree", "core", "clustering"]

    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    ymid = 4.1; ylab = 1.3; fsL = S.FS - 2

    def step(x, k, title, sub):
        ax.add_patch(Circle((x - 0.02, ylab), 0.2, facecolor="black", edgecolor="black", zorder=3))
        ax.text(x - 0.02, ylab - 0.01, str(k), color="white", ha="center", va="center", fontsize=S.FS - 3, fontweight="bold", zorder=4)
        ax.text(x + 0.3, ylab, title, ha="left", va="center", fontsize=fsL, fontweight="bold")
        ax.text(x - 0.22, ylab - 0.36, sub, ha="left", va="top", fontsize=S.FS - 5, linespacing=1.25)

    # 1 input graph
    c1 = 1.0
    draw_graph(ax, G, pos, c1, ymid, 0.72, {v: P["neutral"] for v in G}, 0.17)
    step(0.4, 1, "Graph", "vertices carry\nevidence $X$")

    # 2 enrichment: one small copy of the graph per channel, colored by the channel value
    gx = [2.95, 4.2, 5.45]; gy = [ymid + 1.05, ymid - 1.2]
    for i in range(q):
        cx, cy = gx[i % 3], gy[i // 3]
        v = F[:, i]; lo, hi = (0.0, max(v.max(), 1e-9))
        cols = {u: cm[i](0.12 + 0.88 * (v[u] - lo) / (hi - lo)) for u in G}
        draw_graph(ax, G, pos, cx, cy, 0.47, cols, 0.115, lw=1.6)
        ax.text(cx, cy - 0.8, names[i], ha="center", va="center", fontsize=S.FS - 3)
    ax.text(4.2, ymid + 1.98, "raw and propagated", ha="center", va="center", fontsize=S.FS - 4, color=P["blue_main"], fontweight="bold")
    ax.text(4.2, ymid - 0.3, "structural", ha="center", va="center", fontsize=S.FS - 4, color="#3E8F45", fontweight="bold")
    step(2.65, 2, "Enrich the signal", "$F=[X,\\ \\hat{A}X,\\ \\hat{A}^2X,\\ S]$\nsix channels per vertex")

    # 3 shortest paths give positions
    r = 3
    path = next(p for p in paths if len(p) == r and 6 in p and p[0] == 6)
    c3 = 7.3
    cols = {v: P["highlight"] if v in path else P["neutral"] for v in G}
    draw_graph(ax, G, pos, c3, ymid + 0.7, 0.78, cols, 0.19, text={v: str(j + 1) for j, v in enumerate(path)},
               hl_edges=list(zip(path[:-1], path[1:])), fs=S.FS - 3)
    cM = 0.2; x0 = c3 - 0.5 * r * cM - 0.0; y0 = ymid - 2.25
    Mr = M[r]  # n x r: draw transposed (positions as rows) to keep the panel compact
    xM = c3 - 0.5 * n * cM
    for j in range(r):
        for v in range(n):
            ax.add_patch(Rectangle((xM + v * cM, y0 + (r - 1 - j) * cM + 0.3), cM, cM, facecolor=BLUES(Mr[v, j] / Mr.max()), edgecolor="black", lw=1.4, zorder=3))
        ax.text(xM - 0.1, y0 + (r - 1 - j) * cM + 0.3 + cM / 2, str(j + 1), ha="right", va="center", fontsize=S.FS - 6)
    ax.text(xM + n * cM + 0.12, y0 + 0.3 + r * cM / 2, "$M_3$", ha="left", va="center", fontsize=S.FS - 3)
    ax.text(c3, y0 + 0.12, "vertices", ha="center", va="center", fontsize=S.FS - 6)
    step(6.3, 3, "Count positions", "how often each vertex\nsits at position $j$ of a\nshortest path")

    # 4 blocks and pooling levels
    c = 0.17; xb = 8.85; ytop = ymid + 0.75
    vmax = [max(max((F.T @ M[rr])[i].max() for rr in M), 1e-9) for i in range(q)]
    x = xb
    for rr in sorted(M):
        B = F.T @ M[rr]
        x1 = heat(ax, B, x, ytop, c, cm, vmax)
        ax.text((x + x1) / 2, ytop + q * c + 0.16, f"{rr}", ha="center", va="center", fontsize=S.FS - 5)
        x = x1 + 0.14
    xend = x - 0.14
    ax.text(xb - 0.1, ytop + q * c + 0.16, "$r=$", ha="right", va="center", fontsize=S.FS - 5)
    ax.text((xb + xend) / 2, ytop + q * c + 0.52, "position:  $B_r=F^{\\top}M_r$", ha="center", va="center", fontsize=S.FS - 3, fontweight="bold", color=P["blue_main"])
    ylow = ymid - 1.95
    vl = [max(max((F.T @ M[rr]).sum(1)[i] for rr in M), 1e-9) for i in range(q)]
    x = xb
    for rr in sorted(M):
        heat(ax, (F.T @ M[rr]).sum(1, keepdims=True), x, ylow, c, cm, vl); x += c + 0.14
    xl_end = x - 0.14
    ax.text((xb + xl_end) / 2, ylow - 0.22, "length", ha="center", va="center", fontsize=S.FS - 3, fontweight="bold")
    xg = xend - c
    g = F.sum(0)[:, None]
    heat(ax, g, xg, ylow, c, cm, [max(gi, 1e-9) for gi in g[:, 0]])
    ax.text(xg + c / 2, ylow - 0.22, "global", ha="center", va="center", fontsize=S.FS - 3, fontweight="bold")
    arrow(ax, (xb + 0.45, ytop - 0.1), (xb + 0.45, ylow + q * c + 0.12), lw=2.4)
    ax.text(xb + 0.6, (ytop + ylow + q * c) / 2, "sum over\npositions", ha="left", va="center", fontsize=S.FS - 6, linespacing=1.15)
    arrow(ax, (xl_end + 0.12, ylow + q * c / 2), (xg - 0.12, ylow + q * c / 2), lw=2.4)
    ax.text((xl_end + xg) / 2, ylow + q * c / 2 + 0.16, "drop\npaths", ha="center", va="bottom", fontsize=S.FS - 6, linespacing=1.1)
    step(9.1, 4, "Pool", "three levels of one signal;\nposition is the finest")

    # 5 template network
    xn = 12.2
    ax.add_patch(Polygon([[xn - 0.68, ymid + 1.4], [xn + 0.68, ymid + 1.4], [xn + 0.44, ymid + 0.55], [xn - 0.44, ymid + 0.55]],
                         closed=True, facecolor=P["red_1"], edgecolor="black", lw=2.2, zorder=3))
    ax.text(xn, ymid + 1.0, "templates\n$W_r$", ha="center", va="center", fontsize=S.FS - 6, linespacing=1.1)
    ax.add_patch(FancyBboxPatch((xn - 0.4, ymid - 0.55), 0.8, 0.62, boxstyle="round,pad=0.04,rounding_size=0.1", facecolor=P["red_2"], edgecolor="black", lw=2.2, zorder=3))
    ax.text(xn, ymid - 0.24, "MLP", ha="center", va="center", fontsize=S.FS - 4)
    ax.add_patch(Circle((xn, ymid - 1.45), 0.27, facecolor=P["highlight"], edgecolor="black", lw=2.2, zorder=3))
    ax.text(xn, ymid - 1.45, r"$\hat{y}$", ha="center", va="center", fontsize=S.FS - 2, zorder=4)
    arrow(ax, (xn, ymid + 0.5), (xn, ymid + 0.14), lw=2.4); arrow(ax, (xn, ymid - 0.62), (xn, ymid - 1.14), lw=2.4)
    step(11.75, 5, "Predict", "linear templates\nper length, then\na small head")

    # arrows between stages
    for x0_, x1_ in ((1.88, 2.25), (6.05, 6.42), (8.2, 8.57)):
        arrow(ax, (x0_, ymid), (x1_, ymid))
    arrow(ax, (xend + 0.12, ymid + 1.1), (xn - 0.64, ymid + 1.1), lw=3.0)

    # what is trained
    yb = H - 0.42
    ax.plot([0.3, 11.1], [yb, yb], color="black", lw=2.5); ax.plot([0.3, 0.3], [yb, yb - 0.14], color="black", lw=2.5); ax.plot([11.1, 11.1], [yb, yb - 0.14], color="black", lw=2.5)
    ax.text(5.7, yb + 0.2, "computed once per graph, nothing trained", ha="center", va="center", fontsize=S.FS - 2)
    ax.plot([11.45, 12.9], [yb, yb], color=P["red_strong"], lw=2.5); ax.plot([11.45, 11.45], [yb, yb - 0.14], color=P["red_strong"], lw=2.5); ax.plot([12.9, 12.9], [yb, yb - 0.14], color=P["red_strong"], lw=2.5)
    ax.text(12.18, yb + 0.2, "trained", ha="center", va="center", fontsize=S.FS - 2, color=P["red_strong"])
    S.save(fig, a, "overview", tight=False)


if __name__ == "__main__":
    main()
