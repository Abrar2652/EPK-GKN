#!/usr/bin/env python3
"""Where the gain enters: every arm of the follow-up study as an improvement over the raw model.
Data: analysis/records/followup (training-only allocation, representative path rule), paired exactly as in
make_followup_tables.py (corrected-t interval over folds for REDDIT-BINARY, seed bootstrap for ZINC)."""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import figstyle as S
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_followup_tables import Runs  # noqa: E402

P = S.PALETTE
ARMS = [  # (arm, label, color, hatch)
    ("raw_gpool", "Raw + global mean", P["neutral"], None),
    ("full_len", "Length sum", P["neutral"], None),
    ("full_len_pm", "Length sum, parameter-matched", P["neutral"], None),
    ("full_meanrep", "Block mean repeated", P["neutral"], None),
    ("full_shuf_graph", "Scrambled per graph", P["red_2"], "//"),
    ("full_shuf_shared", "Fixed permutation", P["blue_secondary"], None),
    ("full_pos", "Position (EPK)", P["blue_main"], None),
]
PANELS = [("REDDIT-BINARY", 100.0, "REDDIT-BINARY\naccuracy gain over raw (points)", "{:+.1f}"),
          ("ZINC", 1.0, "ZINC\nMAE reduction over raw", "{:+.3f}")]


def main():
    a = S.cli(__doc__); S.apply()
    R = Runs(S.REV / "records" / "followup")
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True)
    y = np.arange(len(ARMS))[::-1]
    for ax, (ds, scale, xlabel, fmt) in zip(axes, PANELS):
        ax.axvline(0, color="black", lw=2.5, zorder=1)
        ends = []
        for yi, (arm, lab, col, hatch) in zip(y, ARMS):
            e = R.paired((ds, "master", arm, "rep", "train"), (ds, "master", "raw", "rep", "train"))
            m, lo, hi = scale * e["mean"], scale * e["ci"][0], scale * e["ci"][1]
            ax.barh(yi, m, height=0.66, color=col, edgecolor=S.EDGE, linewidth=2.0, hatch=hatch, zorder=2)
            ax.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="none", ecolor="black", elinewidth=2.2, capsize=5, capthick=2.2, zorder=3)
            ends.append((yi, m, lo, hi))
        span = max(h for *_, h in ends) - min(l for _, _, l, _ in ends)
        for yi, m, lo, hi in ends:
            ax.text(max(hi, 0.0) + 0.03 * span, yi, fmt.format(m).replace("-", "\u2212"), va="center", ha="left", fontsize=S.FS - 2)
        ax.set_xlim(min(l for _, _, l, _ in ends) - 0.05 * span, max(h for *_, h in ends) + 0.24 * span)
        ax.set_xlabel(xlabel)
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y); axes[0].set_yticklabels([lab for _, lab, _, _ in ARMS])
    S.save(fig, a, "placement_ladder")


if __name__ == "__main__":
    main()
