#!/usr/bin/env python3
"""Paired validation curves of HSP and EPK over 500 epochs (mean over ten folds, band = one standard error).
Data: <build>/convergence/convergence_validation_curves.csv, written by analyze_convergence.py from results/convergence."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import figstyle as S

P = S.PALETTE
DATASETS = ["MUTAG", "ENZYMES", "IMDB-BINARY", "REDDIT-BINARY"]


def main():
    a = S.cli(__doc__); S.apply()
    V = defaultdict(lambda: np.zeros((10, 500)))
    with open(Path(a.build) / "convergence" / "convergence_validation_curves.csv") as fh:
        for r in csv.DictReader(fh):
            V[(r["dataset"], r["model"])][int(r["fold"]), int(r["completed_epochs"]) - 1] = 100 * float(r["validation_accuracy"])
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.6))
    x = np.arange(1, 501)
    for ax, ds in zip(axes, DATASETS):
        for m, col in (("HSP", P["red_2"]), ("EPK", P["blue_main"])):
            v = V[(ds, m)]; mu = v.mean(0); se = v.std(0, ddof=1) / np.sqrt(10)
            ax.fill_between(x, mu - se, mu + se, color=col, alpha=0.28, lw=0, zorder=2)
            ax.plot(x, mu, color=col, lw=3.2, path_effects=S.outlined(3.2, 2.2), zorder=3)
        for e in (10, 50):
            ax.axvline(e, color="black", lw=1.6, ls=(0, (3, 3)), zorder=1)
        ax.set_xscale("log"); ax.set_xlim(1, 500); ax.set_xticks([1, 10, 100, 500]); ax.set_xticklabels(["1", "10", "100", "500"])
        ax.minorticks_off()
        ax.set_xlabel(f"Completed epochs\n{ds}", fontsize=S.FS)
        ax.tick_params(labelsize=S.FS - 2)
    axes[0].set_ylabel("Validation accuracy (%)")
    handles = [Line2D([0], [0], color=c, lw=3.2, path_effects=S.outlined(3.2, 2.2), label=l) for l, c in (("HSP (raw)", P["red_2"]), ("EPK (enriched)", P["blue_main"]))]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), columnspacing=2.5)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.87, bottom=0.25, wspace=0.27)
    S.save(fig, a, "convergence_curves", tight=False)


if __name__ == "__main__":
    main()
