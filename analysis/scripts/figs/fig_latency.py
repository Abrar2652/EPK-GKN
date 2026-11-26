#!/usr/bin/env python3
"""Unseen-graph latency against graph size for the four models (one point per held-out REDDIT-BINARY graph).
Data: analysis/records/profile/latency_{HSP,EPK,GIN,GPS}.json, written by profile_latency.py."""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import figstyle as S

P = S.PALETTE
MODELS = [("GIN", "GIN", P["neutral"], "o"), ("GPS", "GPS-style", P["green_3"], "^"), ("HSP", "HSP", P["red_2"], "s"), ("EPK", "EPK", P["blue_main"], "D")]


def main():
    a = S.cli(__doc__); S.apply()
    fig, ax = plt.subplots(figsize=(13, 5.6))
    for key, lab, col, mk in MODELS:
        r = json.loads((S.REV / "records" / "profile" / f"latency_{key}.json").read_text())["per_graph"]
        n = np.array([x["nodes"] for x in r]); t = 1000 * np.array([x["total"] for x in r])
        ax.scatter(n, t, s=70 if key != "EPK" else 38, marker=mk, facecolor=col, edgecolor=S.EDGE, linewidth=1.2, alpha=0.9, zorder=3 if key != "EPK" else 4)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Vertices in the graph"); ax.set_ylabel("Latency for one unseen graph (ms)")
    handles = [Line2D([0], [0], marker=mk, color="none", markersize=13, markerfacecolor=col, markeredgecolor=S.EDGE, markeredgewidth=1.6, label=lab) for _, lab, col, mk in MODELS]
    ax.legend(handles=handles, loc="upper left", ncol=1, handletextpad=0.2, borderaxespad=0.2)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.97, bottom=0.15)
    S.save(fig, a, "latency_size", tight=False)


if __name__ == "__main__":
    main()
