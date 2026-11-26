#!/usr/bin/env python3
"""How much the graph vector of the benchmark backend moves under random vertex relabeling, for graphs with and
without tied shortest paths.
Data: analysis/records/relabel/<dataset>_relabel_per_graph.json (mean over ten relabelings per graph) and
<dataset>_relabel_report.json (tolerance), written by relabel_test.py."""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import figstyle as S

P = S.PALETTE
FLOOR = 1e-9  # exact zeros are drawn on this line, labeled 0


def main():
    a = S.cli(__doc__); S.apply()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), sharey=True)
    rng = np.random.default_rng(0)
    for ax, ds in zip(axes, ("REDDIT-BINARY", "ZINC")):
        G = json.loads((S.REV / "records" / "relabel" / f"{ds}_relabel_per_graph.json").read_text())
        tol = json.loads((S.REV / "records" / "relabel" / f"{ds}_relabel_report.json").read_text())["tolerance"]
        ax.axhline(tol, color="black", lw=2.0, ls=(0, (4, 3)), zorder=1)
        x = 0; ticks = []
        for tf in (True, False):
            for key, col in (("raw", P["red_2"]), ("full_pos", P["blue_main"])):
                v = np.array([g[f"{key}_rel_change_mean"] for g in G if g["tie_free"] == tf])
                v = np.maximum(v, FLOOR)
                ax.scatter(x + rng.uniform(-0.27, 0.27, len(v)), v, s=85, facecolor=col, edgecolor=S.EDGE, linewidth=1.3, alpha=0.9, zorder=3)
                med = float(np.median(v))
                ax.plot([x - 0.36, x + 0.36], [med, med], color="black", lw=4.0, zorder=4, solid_capstyle="butt")
                x += 1
            ticks.append((x - 1.5, f"No tied pairs\n({sum(g['tie_free'] for g in G)} graphs)" if tf else f"Tied pairs\n({sum(not g['tie_free'] for g in G)} graphs)"))
            x += 0.6
        ax.set_yscale("log"); ax.set_ylim(FLOOR / 2.5, 0.5)
        ax.set_yticks([FLOOR, 1e-7, 1e-5, 1e-3, 1e-1]); ax.set_yticklabels(["0", r"$10^{-7}$", r"$10^{-5}$", r"$10^{-3}$", r"$10^{-1}$"])
        ax.minorticks_off()
        ax.set_xticks([t for t, _ in ticks]); ax.set_xticklabels([l for _, l in ticks])
        ax.set_xlim(-0.7, x - 0.9); ax.tick_params(axis="x", length=0)
        ax.set_xlabel(ds, labelpad=10)
        ax.text(x - 0.95, tol * 1.6, "tolerance", ha="right", va="bottom", fontsize=S.FS - 3)
    axes[0].set_ylabel("Relative change of the graph\nvector under relabeling")
    handles = [Patch(facecolor=P["red_2"], edgecolor=S.EDGE, linewidth=2.0, label="HSP"), Patch(facecolor=P["blue_main"], edgecolor=S.EDGE, linewidth=2.0, label="EPK")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.0), columnspacing=2.0)
    fig.subplots_adjust(left=0.135, right=0.985, top=0.90, bottom=0.22, wspace=0.07)
    S.save(fig, a, "relabel_mechanism", tight=False)


if __name__ == "__main__":
    main()
