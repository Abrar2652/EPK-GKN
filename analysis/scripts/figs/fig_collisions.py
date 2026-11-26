#!/usr/bin/env python3
"""Share of graph pairs that each pooling level fails to separate, by vertex count, under both invariant rules.
Data: analysis/theory/catalogue_results.json (4-8 vertices), position_witness_search_graph9c.json (9 vertices),
position_witness_fast_graph10c.json (10 vertices; length and position of the default lift only)."""
import json
from math import comb
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import figstyle as S

P = S.PALETTE
LEVELS = [  # key, label, color, marker
    ("raw", "Raw", P["neutral"], "o"),
    ("raw+degree_multiset", "Raw + degree multiset", P["red_1"], "v"),
    ("degree_length", "Degree, length sum", P["red_2"], "s"),
    ("degree_position", "Degree, position", P["red_strong"], "D"),
    ("raw+global_mean_full", "Raw + global mean of lift", P["green_3"], "^"),
    ("full_length", "Lift, length sum", P["blue_secondary"], "s"),
    ("full_position", "Lift, position", P["highlight"], "D"),
]


def load(rule):
    T = S.REV / "theory"
    cat = json.loads((T / "catalogue_results.json").read_text())[rule]
    n9 = json.loads((T / "position_witness_search_graph9c.json").read_text())
    n10 = json.loads((T / "position_witness_fast_graph10c.json").read_text())
    pairs = {k: {} for k, *_ in LEVELS}; total = {}
    for n, d in cat.items():
        total[int(n)] = d["graphs"]
        for k in pairs:
            pairs[k][int(n)] = d["statistics"][k]["pairs"]
    total[9] = n9["graphs"]
    for k in pairs:
        pairs[k][9] = n9[rule]["colliding_pairs"][k]
    total[10] = n10["graphs"]
    same, wit = n10[rule]["exact_pairs_equal_in_length_and_position"], n10[rule]["full_lift_length_to_position_witness_pairs"]
    pairs["full_position"][10] = same; pairs["full_length"][10] = same + wit
    return pairs, total, wit


def main():
    a = S.cli(__doc__); S.apply()
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.4), sharey=True)
    for ax, rule, name in zip(axes, ("all", "tie"), ("all-geodesic rule", "tie-averaged rule")):
        pairs, total, wit = load(rule)
        for k, lab, col, mk in LEVELS:
            xs = [n for n in sorted(pairs[k]) if pairs[k][n] > 0 and n >= 5]
            ys = [pairs[k][n] / comb(total[n], 2) for n in xs]
            top = k == "full_position"
            ax.plot(xs, ys, color=col, lw=2.0 if top else 3.4, ls=(0, (2.5, 2)) if top else "-", marker=mk,
                    markersize=7 if top else 11, markerfacecolor=col, markeredgecolor=S.EDGE, markeredgewidth=1.8,
                    path_effects=S.outlined(2.0 if top else 3.4, 2.4), zorder=4 if top else 3, clip_on=False)
        ax.set_yscale("log"); ax.set_xticks(range(5, 11)); ax.set_xlim(4.7, 10.3)
        ax.set_xlabel(f"Vertices ({name})"); ax.set_ylim(2e-11, 0.4)
        y10 = pairs["full_length"][10] / comb(total[10], 2)
        msg = f"{wit} of {pairs['full_length'][10]:,} pairs\nsplit by position" if wit else "no pair split\nby position"
        ax.annotate(msg, xy=(10, y10), xytext=(6.5, 4e-10), fontsize=S.FS - 2, ha="center", va="center",
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=2.0, shrinkA=4, shrinkB=9))
    axes[0].set_ylabel("Share of graph pairs\nleft unseparated")
    handles = [Line2D([0], [0], color=col, lw=3.4, marker=mk, markersize=11, markerfacecolor=col, markeredgecolor=S.EDGE,
                      markeredgewidth=1.8, path_effects=S.outlined(3.4, 2.4), label=lab) for _, lab, col, mk in LEVELS]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), columnspacing=1.4, handletextpad=0.5, fontsize=S.FS - 2)
    fig.subplots_adjust(left=0.115, right=0.985, top=0.83, bottom=0.125, wspace=0.07)
    S.save(fig, a, "collisions", tight=False)


if __name__ == "__main__":
    main()
