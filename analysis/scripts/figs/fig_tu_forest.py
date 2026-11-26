#!/usr/bin/env python3
"""Enrichment effect on the twelve TU datasets under both path rules, with the share of tied pairs.
Data: <build>/tu_tie/tu_tie_stats.json (written by make_tu_tie_tables.py from records/tu_tie and records/followup)."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import figstyle as S

SHORT = {"PTC_MR": "PTC-MR", "IMDB-BINARY": "IMDB-B", "IMDB-MULTI": "IMDB-M", "REDDIT-BINARY": "REDDIT-B", "REDDIT-MULTI-5K": "REDDIT-M5K"}


def main():
    a = S.cli(__doc__); S.apply()
    t = json.loads((Path(a.build) / "tu_tie" / "tu_tie_stats.json").read_text())
    order = sorted(t, key=lambda d: t[d]["tied_pair_fraction"])
    y = np.arange(len(order))[::-1]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 7.6), sharey=True, gridspec_kw={"width_ratios": [3.1, 1.0]})
    ax.axvline(0, color="black", lw=2.0, ls=(0, (4, 3)), zorder=1)
    spec = [("gain_rep", +0.19, "o", S.PALETTE["red_2"], "One representative path"),
            ("gain_tie", -0.19, "s", S.PALETTE["blue_main"], "Tie-averaged (invariant)")]
    for key, off, mk, col, lab in spec:
        m = np.array([100 * t[d][key]["mean"] for d in order])
        lo = np.array([100 * t[d][key]["ci"][0] for d in order]); hi = np.array([100 * t[d][key]["ci"][1] for d in order])
        ax.errorbar(m, y + off, xerr=[m - lo, hi - m], fmt="none", ecolor="black", elinewidth=2.2, capsize=5, capthick=2.2, zorder=2)
        ax.scatter(m, y + off, s=150, marker=mk, facecolor=col, edgecolor=S.EDGE, linewidth=2.0, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([SHORT.get(d, d) for d in order])
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel("Enrichment effect, EPK $-$ HSP (accuracy points)")
    ax.set_xlim(-8, 9.5); ax.set_xticks([-6, -3, 0, 3, 6, 9])
    handles = [Line2D([0], [0], marker=mk, color="black", lw=2.2, markersize=13, markerfacecolor=col, markeredgecolor=S.EDGE, markeredgewidth=2.0, label=lab)
               for _, _, mk, col, lab in spec]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.58, 1.005), handletextpad=0.5, columnspacing=2.0)
    share = np.array([100 * t[d]["tied_pair_fraction"] for d in order])
    bx.barh(y, share, height=0.62, color=S.PALETTE["neutral"], edgecolor=S.EDGE, linewidth=2.0)
    for yi, s in zip(y, share):
        bx.text(s + 2.5, yi, f"{s:.0f}", va="center", ha="left", fontsize=S.FS - 2)
    bx.set_xlim(0, 108); bx.set_xticks([0, 50, 100])
    bx.set_xlabel("Tied pairs (%)")
    bx.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=0.175, right=0.985, top=0.90, bottom=0.125, wspace=0.07)
    S.save(fig, a, "tu_forest", tight=False)


if __name__ == "__main__":
    main()
