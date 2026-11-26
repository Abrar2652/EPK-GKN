#!/usr/bin/env python3
"""The ten-vertex certificate pair: same layout, the two swapped edges highlighted.
Data: analysis/theory/ten_vertex_witness.json, entry all/certificate (written by check_ten_vertex_witness.py)."""
import json
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import figstyle as S

P = S.PALETTE


def main():
    a = S.cli(__doc__); S.apply()
    c = json.loads((S.REV / "theory" / "ten_vertex_witness.json").read_text())["all"]["certificate"]
    E = [set(map(tuple, map(sorted, c[k]))) for k in ("edges_graph_1", "edges_graph_2")]
    common = E[0] & E[1]
    U = nx.Graph(); U.add_edges_from(E[0] | E[1])
    pos = nx.kamada_kawai_layout(U)
    pos = {v: np.asarray(p) for v, p in pos.items()}
    moved = {v for e in (E[0] ^ E[1]) for v in e}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    for ax, edges, col, name in zip(axes, E, (P["red_strong"], P["blue_secondary"]), ("$G_{10}$", "$H_{10}$")):
        for u, v in sorted(common):
            ax.plot(*zip(pos[u], pos[v]), color="black", lw=2.6, zorder=1, solid_capstyle="round")
        for u, v in sorted(edges - common):
            ax.plot(*zip(pos[u], pos[v]), color=col, lw=6.5, zorder=2, solid_capstyle="round", path_effects=S.outlined(6.5, 3.2))
        deg = {v: sum(v in e for e in edges) for v in U}
        for v in U:
            ax.scatter(*pos[v], s=1150, facecolor=P["highlight"] if v in moved else P["neutral"], edgecolor=S.EDGE, linewidth=2.5, zorder=3)
            ax.text(*pos[v], str(deg[v]), ha="center", va="center", fontsize=S.FS, zorder=4)
        ax.set_xlabel(name, labelpad=2)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.margins(0.09)
    S.save(fig, a, "ten_vertex")


if __name__ == "__main__":
    main()
