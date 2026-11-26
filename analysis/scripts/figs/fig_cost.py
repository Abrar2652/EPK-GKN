#!/usr/bin/env python3
"""Cumulative wall time against the number of fits on REDDIT-BINARY: one-time feature build plus cheap fits
versus no build and expensive fits.
Data: analysis/records/profile/preprocess_*_rep*.json (feature build) and profile_rest.json (fit times)."""
import json
import numpy as np
import matplotlib.pyplot as plt
import figstyle as S

P = S.PALETTE


def main():
    a = S.cli(__doc__); S.apply()
    D = S.REV / "records" / "profile"
    rest = json.loads((D / "profile_rest.json").read_text())
    build, fit = {}, {}
    for key in ("HSP-GKN-reimpl", "EPK-GKN"):
        build[key] = float(np.median([json.loads(p.read_text())["build_seconds"] for p in sorted(D.glob(f"preprocess_{key}_rep*.json"))]))
        fit[key] = float(np.median([r["grid_seconds"] for r in rest["models"][key]["fit_repetitions"]]))
    gin = float(rest["gin"]["grid_seconds"])
    k = np.linspace(0, 12, 200)
    fig, ax = plt.subplots(figsize=(13, 5.8))
    series = [("GIN", 0.0, gin, P["neutral"], "-"),
              ("HSP", build["HSP-GKN-reimpl"], fit["HSP-GKN-reimpl"], P["red_2"], "-"),
              ("EPK", build["EPK-GKN"], fit["EPK-GKN"], P["blue_main"], "-")]
    for lab, b, f, col, ls in series:
        ax.plot(k, (b + f * k) / 60, color=col, lw=4.5, ls=ls, path_effects=S.outlined(4.5), zorder=3, solid_capstyle="butt")
    labels_y = {"GIN": gin * 12 / 60, "HSP": (build["HSP-GKN-reimpl"] + 12 * fit["HSP-GKN-reimpl"]) / 60,
                "EPK": (build["EPK-GKN"] + 12 * fit["EPK-GKN"]) / 60}
    for lab, yv in labels_y.items():
        ax.text(12.2, yv, lab, va="center", ha="left")
    for key, col in (("EPK-GKN", P["blue_main"]), ("HSP-GKN-reimpl", P["red_2"])):
        kx = build[key] / (gin - fit[key]); yx = gin * kx / 60
        ax.plot([kx, kx], [0, yx], color="black", lw=2.0, ls=(0, (4, 3)), zorder=2)
        ax.scatter([kx], [yx], s=230, facecolor=col, edgecolor=S.EDGE, linewidth=2.2, zorder=5)
        print(f"break-even {key} vs GIN: {kx:.2f} fits")
        ax.text(kx - 0.12 if key == "EPK-GKN" else kx + 0.12, 2.0, f"{kx:.1f}", ha="right" if key == "EPK-GKN" else "left", va="bottom", fontsize=S.FS - 1)
    ax.set_xlim(0, 12); ax.set_ylim(0, 70); ax.set_xticks(range(0, 13, 2))
    ax.set_xlabel("Fits (validation grid on one fold)"); ax.set_ylabel("Cumulative wall time (min)")
    fig.subplots_adjust(left=0.085, right=0.92, top=0.97, bottom=0.14)
    S.save(fig, a, "cost_breakeven", tight=False)


if __name__ == "__main__":
    main()
