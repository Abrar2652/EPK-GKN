#!/usr/bin/env python3
"""Publication figures for EPK-GKN.

Style contract: no chart titles or subtitles; every marker, bar and line carries a black edge;
legends never sit on top of data (they are placed outside the axes); no two text items overlap.
Each figure is verified by ``check_figure`` after drawing and the run aborts on a violation.
Outputs: paper_outputs/figures/<name>.{pdf,png} and paper_outputs/tex/figures.tex (captions with a
single takeaway plus a comment block naming the result file and the claim each figure supports).
"""
from __future__ import annotations
import argparse, glob, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from scipy.stats import t as student_t

# ----------------------------------------------------------------------------- style
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'legend.frameon': False,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8,
    'xtick.major.width': 0.8, 'ytick.major.width': 0.8, 'xtick.direction': 'out', 'ytick.direction': 'out',
    'lines.linewidth': 1.8, 'lines.markersize': 5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.dpi': 300, 'figure.dpi': 110, 'axes.grid': False,
})
OKABE = {'blue': '#0072B2', 'verm': '#D55E00', 'green': '#009E73', 'purple': '#CC79A7', 'orange': '#E69F00',
         'sky': '#56B4E9', 'yellow': '#F0E442', 'black': '#000000', 'gray': '#7F7F7F'}
MODEL_COLOR = {'HSP-GKN-reimpl': OKABE['blue'], 'EPK-GKN': OKABE['verm'], 'GIN': OKABE['green'], 'PNA': OKABE['purple'], 'GraphGPS': OKABE['orange']}
MODEL_LABEL = {'HSP-GKN-reimpl': 'HSP-GKN', 'EPK-GKN': 'EPK-GKN', 'GIN': 'GIN', 'PNA': 'PNA', 'GraphGPS': 'GraphGPS'}
MODEL_MARKER = {'HSP-GKN-reimpl': 'o', 'EPK-GKN': 'D', 'GIN': 's', 'PNA': '^', 'GraphGPS': 'v'}
EVIDENCE = {'REDDIT-BINARY': 'degree only', 'REDDIT-MULTI-5K': 'degree only', 'COLLAB': 'degree only', 'IMDB-BINARY': 'degree only', 'IMDB-MULTI': 'degree only',
            'MUTAG': 'node labels', 'PTC_MR': 'node labels', 'NCI1': 'node labels', 'DD': 'node labels',
            'BZR': 'labels + attributes', 'ENZYMES': 'labels + attributes', 'PROTEINS': 'labels + attributes'}
EVID_COLOR = {'degree only': OKABE['verm'], 'node labels': OKABE['blue'], 'labels + attributes': OKABE['green']}
EVID_MARKER = {'degree only': 'o', 'node labels': 's', 'labels + attributes': 'D'}
TU_ORDER = ['MUTAG', 'PTC_MR', 'BZR', 'NCI1', 'ENZYMES', 'PROTEINS', 'DD', 'IMDB-BINARY', 'IMDB-MULTI', 'COLLAB', 'REDDIT-BINARY', 'REDDIT-MULTI-5K']
BOLD = [pe.Stroke(linewidth=3.0, foreground='black'), pe.Normal()]   # black edge under a coloured line
EDGE = dict(markeredgecolor='black', markeredgewidth=0.7)
FULL, HALF = 5.5, 2.7   # inches: NeurIPS/ICLR text width and half width


def short(name: str) -> str:
    return {'REDDIT-MULTI-5K': 'REDDIT-M5K', 'REDDIT-BINARY': 'REDDIT-B', 'IMDB-BINARY': 'IMDB-B', 'IMDB-MULTI': 'IMDB-M'}.get(name, name)


def corrected_ci(units: np.ndarray, k_folds: int = 10):
    x = np.asarray(units, float); x = x[np.isfinite(x)]; n = len(x)
    if n < 2: return (np.nan, np.nan, np.nan)
    m = x.mean(); s = x.std(ddof=1); se = np.sqrt((1.0 / n + 1.0 / (k_folds - 1)) * s * s); crit = student_t.ppf(0.975, n - 1)
    return (m, m - crit * se, m + crit * se)


def fold_ci_band(vals: np.ndarray):
    """mean and 95% CI half-width across folds (plain t interval, for shaded bands)."""
    v = np.asarray(vals, float); v = v[np.isfinite(v)]; n = len(v)
    if n < 2: return (v.mean() if n else np.nan, 0.0)
    return (v.mean(), student_t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n))


def bold_line(ax, x, y, color, ls='-', marker=None, label=None, lw=1.8, ms=5, zorder=3):
    return ax.plot(x, y, ls=ls, color=color, lw=lw, marker=marker, ms=ms, label=label, path_effects=BOLD, zorder=zorder, **EDGE)


def _unused_outside_legend(ax, handles=None, labels=None, ncol=3, where='top', pad=0.02):
    if where == 'top':
        return ax.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 1.0 + pad), ncol=ncol, borderaxespad=0.0, handlelength=1.8, columnspacing=1.2)
    if where == 'right':
        return ax.legend(handles, labels, loc='center left', bbox_to_anchor=(1.0 + pad, 0.5), ncol=1, borderaxespad=0.0, handlelength=1.8)
    return ax.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, -0.22 - pad), ncol=ncol, borderaxespad=0.0, handlelength=1.8, columnspacing=1.2)


# ----------------------------------------------------------------------------- verification
def _line_samples(ax, step=2.0):
    """Display-space points sampled every `step` px along every line segment of an axes (plus scatter offsets)."""
    pts = []
    for line in ax.lines:
        xy = line.get_xydata(); xy = xy[np.isfinite(xy).all(axis=1)]
        if not len(xy): continue
        d = ax.transData.transform(xy)
        if len(d) == 1: pts.append(d); continue
        for k in range(len(d) - 1):
            n = max(2, int(np.hypot(*(d[k + 1] - d[k])) / step) + 1); pts.append(np.linspace(d[k], d[k + 1], n))
    for coll in ax.collections:
        off = coll.get_offsets()
        if len(off): pts.append(ax.transData.transform(np.asarray(off)))
    return np.vstack(pts) if pts else np.zeros((0, 2))


def _bbox_of(artist, r):
    try:
        return artist.get_window_extent(r)
    except Exception:
        return None


def _visible_texts(fig):
    """Texts that are actually rendered: in-view tick labels, axis labels, annotations, legend and figure texts."""
    out = []
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                loc = tick.get_loc()
                if lo - 1e-9 <= loc <= hi + 1e-9:
                    for lab in (tick.label1, tick.label2):
                        if lab.get_visible() and lab.get_text().strip(): out.append(lab)
            if axis.label.get_visible() and axis.label.get_text().strip(): out.append(axis.label)
        out += [t for t in ax.texts if t.get_visible() and t.get_text().strip()]
        leg = ax.get_legend()
        if leg is not None: out += [t for t in leg.get_texts() if t.get_text().strip()]
    for leg in fig.legends: out += [t for t in leg.get_texts() if t.get_text().strip()]
    out += [t for t in fig.texts if t.get_visible() and t.get_text().strip()]
    return out


def check_figure(fig, name: str, extra_points=None):
    """Violations: text/text overlaps, legends intersecting axes areas, annotations covering data points, clipped text."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); issues = []
    boxes = []
    for t in _visible_texts(fig):
        b = _bbox_of(t, r)
        if b is not None and b.width > 0 and b.height > 0: boxes.append((t, b))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (ti, bi), (tj, bj) = boxes[i], boxes[j]
            if bi.overlaps(bj):
                inter = Bbox.intersection(bi, bj)
                if inter is not None and inter.width * inter.height > 1.5:
                    issues.append(f"text overlap: '{ti.get_text()[:25]}' <-> '{tj.get_text()[:25]}'")
    legends = [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None] + list(fig.legends)
    for leg in legends:
        lb = leg.get_window_extent(r)
        for ax in fig.axes:
            ab = ax.get_window_extent(r)
            if lb.overlaps(ab):
                inter = Bbox.intersection(lb, ab)
                if inter is not None and inter.width * inter.height > 1.5: issues.append('legend overlaps an axes area')
        fb = fig.bbox
        if lb.x0 < fb.x0 - 0.5 or lb.x1 > fb.x1 + 0.5 or lb.y0 < fb.y0 - 0.5 or lb.y1 > fb.y1 + 0.5: issues.append('legend outside the figure canvas')
    for ax in fig.axes:
        P = _line_samples(ax)
        if extra_points and ax in extra_points: P = np.vstack([P, ax.transData.transform(np.asarray(extra_points[ax]))])
        if not len(P): continue
        for t in ax.texts:
            b = _bbox_of(t, r)
            if b is None: continue
            inside = (P[:, 0] > b.x0 - 1) & (P[:, 0] < b.x1 + 1) & (P[:, 1] > b.y0 - 1) & (P[:, 1] < b.y1 + 1)
            if inside.any(): issues.append(f"annotation '{t.get_text()[:25]}' covers {int(inside.sum())} data point(s)")
    for t, b in boxes:
        if b.x0 < fig.bbox.x0 - 0.5 or b.x1 > fig.bbox.x1 + 0.5 or b.y0 < fig.bbox.y0 - 0.5 or b.y1 > fig.bbox.y1 + 0.5:
            issues.append(f"text '{t.get_text()[:25]}' clipped by the canvas")
    return issues


def corner_label(ax, text, fig, fontsize=7):
    """Put a panel tag in the corner that holds no data (checked in display space after layout)."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); P = _line_samples(ax)
    for (x, y, ha, va) in [(0.03, 0.95, 'left', 'top'), (0.97, 0.95, 'right', 'top'), (0.03, 0.05, 'left', 'bottom'), (0.97, 0.05, 'right', 'bottom')]:
        t = ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=fontsize, fontweight='bold', zorder=6)
        b = t.get_window_extent(r); pad = 2
        hit = ((P[:, 0] > b.x0 - pad) & (P[:, 0] < b.x1 + pad) & (P[:, 1] > b.y0 - pad) & (P[:, 1] < b.y1 + pad)).any()
        others = [o for o in ax.texts if o is not t]
        hit_txt = any(b.overlaps(o.get_window_extent(r)) for o in others)
        if not hit and not hit_txt: return t
        t.remove()
    return ax.text(0.03, 0.95, text, transform=ax.transAxes, ha='left', va='top', fontsize=fontsize, fontweight='bold', zorder=6)


def top_legend(fig, handles, labels, ncol):
    return fig.legend(handles, labels, loc='outside upper center', ncol=ncol, handlelength=1.8, columnspacing=1.3, borderaxespad=0.2)


class Registry:
    def __init__(self, out_dir: Path, tex_path: Path):
        self.out_dir, self.tex_path, self.entries, self.failures = out_dir, tex_path, [], []

    def save(self, fig, name, caption, files, supports, label, width='\\linewidth', extra_points=None):
        fig.canvas.draw()
        issues = check_figure(fig, name, extra_points)
        for ext in ('pdf', 'png'):
            fig.savefig(self.out_dir / f'{name}.{ext}', bbox_inches='tight', pad_inches=0.02)
        plt.close(fig)
        status = 'OK' if not issues else 'VIOLATIONS: ' + '; '.join(issues)
        print(f'[figure] {name}: {status}', flush=True)
        if issues: self.failures.append((name, issues))
        self.entries.append(dict(name=name, caption=caption, files=files, supports=supports, label=label, width=width))

    def write_tex(self):
        L = ['% Auto-generated by scripts/paper_figures.py -- figures live in paper_outputs/figures/',
             '% Each block: the result file(s) the figure is computed from and the claim it supports, then the figure environment.', '']
        for e in self.entries:
            L += ['% ' + '-' * 90, f"% Figure file : figures/{e['name']}.pdf", f"% Result file : {e['files']}", f"% Supports    : {e['supports']}", '% ' + '-' * 90,
                  '\\begin{figure}[t]', '\\centering', f"\\includegraphics[width={e['width']}]{{figures/{e['name']}.pdf}}",
                  f"\\caption{{{e['caption']}}}", f"\\label{{{e['label']}}}", '\\end{figure}', '']
        self.tex_path.write_text('\n'.join(L))


# ----------------------------------------------------------------------------- data
def load(root: Path):
    po = root / 'paper_outputs'
    D = dict(A=pd.read_csv(po / 'all_runs.csv'), P=pd.read_csv(po / 'paired_comparisons.csv'), S=pd.read_csv(po / 'summary.csv'),
             E=pd.read_csv(po / 'efficiency_runs.csv'), X=pd.read_csv(po / 'expressivity_atlas.csv'), R=pd.read_csv(po / 'expressivity_refinement.csv'),
             SC=pd.read_csv(po / 'synthetic_scaling.csv'), PS=json.loads((po / 'dataset_path_stats.json').read_text()),
             CS=pd.read_csv(po / 'convergence_summary.csv'))
    hist = []
    for f in glob.glob(str(root / 'results' / 'convergence' / '*.json')):
        d = json.loads(Path(f).read_text())
        if d.get('status') != 'ok': continue
        for h in d['history']: hist.append({'dataset': d['dataset'], 'model': d['model'], 'fold': d['fold'], 'epoch': h['epoch'], 'val': h['val']})
    D['H'] = pd.DataFrame(hist)
    return D


def fold_matrix(A, suite, model, datasets, sweep=None):
    g = A[(A.suite == suite) & (A.model == model)]
    if sweep: g = g[np.isclose(g[sweep[0]], sweep[1])]
    return g.pivot_table(index='dataset', columns='fold', values='test_metric').reindex(datasets)


# ----------------------------------------------------------------------------- figures
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter


def fig_paired_forest(D, reg):
    A = D['A']
    hsp = fold_matrix(A, 'tu_main', 'HSP-GKN-reimpl', TU_ORDER); epk = fold_matrix(A, 'tu_main', 'EPK-GKN', TU_ORDER)
    delta = (epk - hsp) * 100; order = delta.mean(axis=1).sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(HALF + 1.4, 3.4), layout='constrained'); rng = np.random.default_rng(0)
    for i, ds in enumerate(order):
        d = delta.loc[ds].to_numpy(); m, lo, hi = corrected_ci(d); ev = EVIDENCE[ds]; c = EVID_COLOR[ev]
        ax.scatter(d, i + rng.uniform(-0.2, 0.2, len(d)), s=11, color='white', edgecolor='black', linewidth=0.5, zorder=3)
        ax.plot([lo, hi], [i, i], color='black', lw=1.4, zorder=4, solid_capstyle='butt')
        sig = lo > 0 or hi < 0
        ax.plot([m], [i], marker=EVID_MARKER[ev], ms=7, color=c if sig else 'white', markeredgecolor='black', markeredgewidth=1.0, zorder=5, ls='none')
    ax.axvline(0, color='black', lw=0.9, ls='--', zorder=1)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([short(d) for d in order]); ax.set_xlim(-11.5, 10.5)
    ax.set_xlabel('EPK-GKN $-$ HSP-GKN per outer fold (accuracy points)')
    h = [Line2D([], [], marker=EVID_MARKER[e], color=EVID_COLOR[e], ls='none', ms=6, markeredgecolor='black', label=e) for e in EVID_COLOR]
    h += [Line2D([], [], marker='o', color='white', ls='none', ms=4, markeredgecolor='black', label='single fold'),
          Line2D([], [], marker='D', color='white', ls='none', ms=6, markeredgecolor='black', label='mean, 95% CI covers 0')]
    top_legend(fig, h, [x.get_label() for x in h], ncol=3)
    reg.save(fig, 'fig_paired_forest',
             'Inside-path enrichment improves on HSP-GKN only where node evidence is a single degree scalar: REDDIT-BINARY is the sole dataset whose corrected 95\\% interval excludes zero, and every molecular interval covers it.',
             'paper_outputs/all_runs.csv (suite=tu_main, fold-wise EPK-GKN minus HSP-GKN); intervals as in paper_outputs/paired_epk_vs_hsp.csv',
             'RESULTS_SUMMARY.md Section 1: the EPK-HSP gain is regime-dependent and significant only on REDDIT-BINARY (+3.0, corrected p=0.003)',
             'fig:paired-forest', width='0.75\\linewidth')


def fig_placement_ladder(D, reg):
    A = D['A']; datasets = ['MUTAG', 'ENZYMES', 'IMDB-BINARY', 'IMDB-MULTI', 'REDDIT-BINARY', 'REDDIT-MULTI-5K']
    variants = [('PostPool-Enrichment', 'post-pool', OKABE['sky'], 'v'), ('LengthOnly-Enrichment', 'length-only', OKABE['green'], 's'),
                ('PositionShuffle-Enrichment', 'position-shuffle', OKABE['gray'], 'X'), ('InsidePath-EPK', 'inside-path (EPK)', OKABE['verm'], 'D')]
    raw = fold_matrix(A, 'placement', 'Raw-HSP', datasets)
    fig, ax = plt.subplots(figsize=(HALF + 1.5, 3.2), layout='constrained')
    off = {'PostPool-Enrichment': -0.27, 'LengthOnly-Enrichment': -0.09, 'PositionShuffle-Enrichment': 0.09, 'InsidePath-EPK': 0.27}
    for i, ds in enumerate(datasets):
        for key, lab, c, mk in variants:
            d = (fold_matrix(A, 'placement', key, datasets).loc[ds] - raw.loc[ds]).to_numpy() * 100; m, lo, hi = corrected_ci(d); y = i + off[key]
            ax.plot([lo, hi], [y, y], color='black', lw=1.1, zorder=3)
            ax.plot([m], [y], marker=mk, ms=6.5, color=c, markeredgecolor='black', markeredgewidth=0.8, ls='none', zorder=4)
    ax.axvline(0, color='black', lw=0.9, ls='--', zorder=1)
    for i in range(len(datasets) - 1): ax.axhline(i + 0.5, color='#DDDDDD', lw=0.6, zorder=0)
    ax.set_yticks(range(len(datasets))); ax.set_yticklabels([short(d) for d in datasets]); ax.invert_yaxis()
    ax.set_xlabel('change vs. raw HSP features, paired by fold (accuracy points)')
    h = [Line2D([], [], marker=mk, color=c, ls='none', ms=6, markeredgecolor='black', label=lab) for _, lab, c, mk in variants]
    top_legend(fig, h, [x.get_label() for x in h], ncol=4)
    reg.save(fig, 'fig_placement_ladder',
             'Routing the enriched signal by path length is what matters: length-only enrichment tracks the full inside-path model, post-pooling recovers only part of the gain, and shuffling positions is the worst variant on every dataset.',
             'paper_outputs/all_runs.csv (suite=placement; fold-wise difference of each variant to Raw-HSP, Nadeau-Bengio corrected 95% CI)',
             'RESULTS_SUMMARY.md Section 2: coarse-but-consistent coordinates; inside-path > post-pool on 5/6, length-only ~ inside-path, shuffle worst everywhere',
             'fig:placement-ladder', width='0.82\\linewidth')


def fig_degradation(D, reg):
    A = D['A']; datasets = ['MUTAG', 'BZR', 'ENZYMES', 'PROTEINS']; keeps = [1.0, 0.75, 0.5, 0.25, 0.0]
    majority = {'MUTAG': 0.665, 'BZR': 0.788, 'ENZYMES': 0.167, 'PROTEINS': 0.596}
    fig, axes = plt.subplots(1, 4, figsize=(FULL, 2.45), layout='constrained'); xs = np.arange(len(keeps)); xc = [5.45, 6.45]
    for ax, ds in zip(axes, datasets):
        for model, stem, c, mk in [('HSP', 'HSP-under-degradation', OKABE['blue'], 'o'), ('EPK', 'EPK-under-degradation', OKABE['verm'], 'D')]:
            means, half = [], []
            for k in keeps:
                v = fold_matrix(A, 'feature_degradation', stem, [ds], ('sweep_evidence_keep_prob', k)).loc[ds].to_numpy() * 100; m, h = fold_ci_band(v); means.append(m); half.append(h)
            means, half = np.array(means), np.array(half)
            ax.fill_between(xs, means - half, means + half, color=c, alpha=0.18, lw=0, zorder=1); bold_line(ax, xs, means, c, marker=mk, ms=4)
            for x, ctrl in zip(xc, ['constant', 'degree']):
                v = fold_matrix(A, 'feature_degradation', f'{model}-{ctrl}', [ds]).loc[ds].to_numpy() * 100; m, h = fold_ci_band(v)
                ax.errorbar([x], [m], yerr=[h], fmt=mk, color=c, ms=4, ecolor='black', elinewidth=0.9, capsize=2, zorder=4, **EDGE)
        ax.axhline(majority[ds] * 100, color='black', lw=1.0, ls=(0, (3, 2)), zorder=2)
        ax.set_xticks(list(xs) + xc); ax.set_xticklabels(['1', '.75', '.5', '.25', '0', 'C', 'D']); ax.set_xlim(-0.4, 6.95); ax.axvline(4.7, color='#BBBBBB', lw=0.6, zorder=0)
    axes[0].set_ylabel('test accuracy (%)'); fig.supxlabel('fraction of raw node evidence kept  |  C: evidence replaced by a constant, D: by the degree', fontsize=7.5)
    for ax, ds in zip(axes, datasets): corner_label(ax, short(ds), fig)
    h = [Line2D([], [], color=OKABE['blue'], marker='o', ms=4, markeredgecolor='black', label='HSP-GKN'), Line2D([], [], color=OKABE['verm'], marker='D', ms=4, markeredgecolor='black', label='EPK-GKN'),
         Line2D([], [], color='black', ls=(0, (3, 2)), label='majority-class rate')]
    top_legend(fig, h, [x.get_label() for x in h], ncol=3)
    reg.save(fig, 'fig_degradation',
             'When raw node evidence is removed entirely, HSP-GKN collapses to the majority-class rate while EPK-GKN stays 5 to 19 points above it, but with partial evidence the two models are indistinguishable.',
             'paper_outputs/all_runs.csv (suite=feature_degradation: keep-fraction sweep, constant and degree-only controls; bands are 95% t intervals over 10 folds)',
             'RESULTS_SUMMARY.md Section 3: feature-poor advantage holds only in the no-evidence limit; the graded curve is not monotone',
             'fig:degradation')


def fig_ablation_matrix(D, reg):
    A = D['A']; datasets = ['MUTAG', 'PTC_MR', 'BZR', 'ENZYMES', 'IMDB-BINARY', 'IMDB-MULTI']
    variants = ['K1', 'K2', 'Degree', 'Core', 'Clustering', 'AllStruct', 'K2+Struct', 'K2+Struct+Sq']
    labels = ['K=1', 'K=2', 'degree', 'core', 'clust.', 'all\nstruct.', 'K=2 +\nstruct.', 'K=2 + str.\n+ squares']
    raw = fold_matrix(A, 'ablations', 'Raw', datasets)
    M = np.zeros((len(datasets), len(variants))); W = np.zeros_like(M, dtype=int); Lo = np.zeros_like(M, dtype=int)
    for j, v in enumerate(variants):
        d = (fold_matrix(A, 'ablations', v, datasets) - raw) * 100; M[:, j] = d.mean(axis=1).to_numpy(); W[:, j] = (d > 0).sum(axis=1).to_numpy(); Lo[:, j] = (d < 0).sum(axis=1).to_numpy()
    fig, ax = plt.subplots(figsize=(FULL, 2.9), layout='constrained')
    vmax = 6.0; im = ax.imshow(M, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
    ax.set_xticks(range(len(variants))); ax.set_xticklabels(labels, fontsize=6.8); ax.set_yticks(range(len(datasets))); ax.set_yticklabels([short(d) for d in datasets])
    ax.set_xticks(np.arange(-0.5, len(variants), 1), minor=True); ax.set_yticks(np.arange(-0.5, len(datasets), 1), minor=True)
    ax.grid(which='minor', color='black', lw=0.8); ax.tick_params(which='minor', length=0)
    for i in range(len(datasets)):
        for j in range(len(variants)):
            dark = abs(M[i, j]) > 3.2
            ax.text(j, i - 0.14, f'{M[i, j]:+.1f}', ha='center', va='center', fontsize=7, fontweight='bold', color='white' if dark else 'black')
            ax.text(j, i + 0.27, f'{W[i, j]}/{Lo[i, j]}', ha='center', va='center', fontsize=5.5, color='white' if dark else '#333333')
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_linewidth(0.8)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label('$\\Delta$ accuracy vs. raw (points)'); cb.outline.set_linewidth(0.8)
    ax.set_xlabel('cell: mean change over 10 folds (wins / losses)')
    reg.save(fig, 'fig_ablation_matrix',
             'Two-step propagation (K=2) is the workhorse of the enrichment, and stacking structural channels on top of it adds nothing on any dataset while squares hurt.',
             'paper_outputs/all_runs.csv (suite=ablations; cell = mean fold-wise change vs. Raw over 10 folds, small text = wins/losses)',
             'RESULTS_SUMMARY.md Section 4: K2 is the core component; K2+Struct is not the best variant on most datasets',
             'fig:ablation-matrix')


def fig_convergence(D, reg):
    H, CS = D['H'], D['CS']; datasets = ['MUTAG', 'ENZYMES', 'IMDB-BINARY', 'REDDIT-BINARY']
    fig, axes = plt.subplots(1, 4, figsize=(FULL, 2.4), layout='constrained')
    for ax, ds in zip(axes, datasets):
        for model, c, mk in [('HSP-GKN-reimpl', OKABE['blue'], 'o'), ('EPK-GKN', OKABE['verm'], 'D')]:
            g = H[(H.dataset == ds) & (H.model == model)].pivot_table(index='epoch', columns='fold', values='val') * 100
            m = g.mean(axis=1); sd = g.std(axis=1); ep = m.index.to_numpy()
            ax.fill_between(ep, (m - sd).to_numpy(), (m + sd).to_numpy(), color=c, alpha=0.16, lw=0, zorder=1)
            ax.plot(ep, m.to_numpy(), color=c, lw=1.1, path_effects=[pe.Stroke(linewidth=1.9, foreground='black'), pe.Normal()], zorder=3)
            e95 = CS[(CS.dataset == ds) & (CS.model == model)].epoch_to_95pct_mean.iloc[0]
            ax.plot([e95], [np.interp(e95, ep, m.to_numpy())], marker=mk, ms=7, color=c, ls='none', markeredgecolor='black', markeredgewidth=1.0, zorder=5)
        ax.set_xlim(0, 300); ax.set_xticks([0, 100, 200, 300])
    axes[0].set_ylabel('validation accuracy (%)'); fig.supxlabel('epoch (500-epoch runs, no early stopping; first 300 shown)', fontsize=7.5)
    for ax, ds in zip(axes, datasets): corner_label(ax, short(ds), fig)
    h = [Line2D([], [], color=OKABE['blue'], marker='o', ms=5, markeredgecolor='black', label='HSP-GKN'), Line2D([], [], color=OKABE['verm'], marker='D', ms=5, markeredgecolor='black', label='EPK-GKN'),
         Line2D([], [], color='white', marker='o', ms=5, markeredgecolor='black', ls='none', label='epoch reaching 95% of best validation accuracy')]
    top_legend(fig, h, [x.get_label() for x in h], ncol=3)
    reg.save(fig, 'fig_convergence',
             'Enrichment changes the optimization path, not just the endpoint: on the degree-only social graphs EPK-GKN reaches 95\\% of its best validation accuracy in roughly a third of the epochs HSP-GKN needs.',
             'results/convergence/*.json (validation history per fold, 500 epochs, no early stopping); markers from paper_outputs/convergence_summary.csv',
             'RESULTS_SUMMARY.md Section 5: epochs to 95% IMDB-B 17.9 -> 6.4, REDDIT-B 16.7 -> 4.7; ENZYMES converges slower',
             'fig:convergence')


def fig_cost_accuracy(D, reg):
    E, S = D['E'], D['S']; datasets = ['MUTAG', 'ENZYMES', 'IMDB-BINARY', 'REDDIT-BINARY', 'ZINC', 'ogbg-molhiv']
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.9), layout='constrained')
    for ax, ds in zip(axes.ravel(), datasets):
        suite = 'modern_main' if ds in ('ZINC', 'ogbg-molhiv') else 'tu_main'
        for model in ['HSP-GKN-reimpl', 'EPK-GKN', 'GIN', 'GraphGPS']:
            e = E[(E.dataset == ds) & (E.model == model)]; s = S[(S.suite == suite) & (S.dataset == ds) & (S.model == model)]
            if e.empty or s.empty: continue
            x = float(e.train_seconds_per_epoch.iloc[0] * 1000); sc = 1 if ds == 'ZINC' else 100; y = float(s['mean'].iloc[0]) * sc; yerr = float(s['std'].iloc[0]) * sc
            ax.errorbar([x], [y], yerr=[yerr], fmt=MODEL_MARKER[model], color=MODEL_COLOR[model], ms=7, ecolor='black', elinewidth=0.8, capsize=2, zorder=4, **EDGE)
        ax.set_xscale('log'); ax.xaxis.set_major_locator(LogLocator(base=10, numticks=6)); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel('MAE (lower is better)' if ds == 'ZINC' else ('ROC-AUC (%)' if ds == 'ogbg-molhiv' else 'accuracy (%)'))
        lo, hi = ax.get_ylim(); ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.15 * (hi - lo))
        x0, x1 = ax.get_xlim(); ax.set_xlim(x0 / 2.5, x1 * 2.5)
    fig.supxlabel('training time per epoch (ms, log scale; isolated single-process runs)', fontsize=7.5)
    for ax, ds in zip(axes.ravel(), datasets): corner_label(ax, short(ds), fig)
    h = [Line2D([], [], marker=MODEL_MARKER[m], color=MODEL_COLOR[m], ls='none', ms=6, markeredgecolor='black', label=MODEL_LABEL[m]) for m in ['HSP-GKN-reimpl', 'EPK-GKN', 'GIN', 'GraphGPS']]
    top_legend(fig, h, [x.get_label() for x in h], ncol=4)
    reg.save(fig, 'fig_cost_accuracy',
             'With cached features the kernel models train one to three orders of magnitude faster per epoch than the GNNs at comparable accuracy, and GraphGPS pays the most for no consistent gain.',
             'paper_outputs/efficiency_runs.csv (isolated single-process timing, x axis) joined with paper_outputs/summary.csv (10-fold / 5-seed accuracy, y axis)',
             'RESULTS_SUMMARY.md Section 7: 14-90 ms/epoch (kernels) vs 54-460 ms (GIN) vs up to 29.8 s (GraphGPS, REDDIT-B); efficiency is the kernel models\' strongest card',
             'fig:cost-accuracy')


def fig_expressivity(D, reg):
    X, R = D['X'], D['R']
    reps = [('raw', 'raw all-geodesic', OKABE['gray'], 'o'), ('raw_plus_degree_multiset', 'raw + pooled degree multiset', OKABE['blue'], 'v'),
            ('inside_degree', 'inside-path degree', OKABE['sky'], 's'), ('inside_k2_struct', 'inside-path K=2 + struct. (EPK)', OKABE['verm'], 'D')]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.6), layout='constrained', gridspec_kw={'width_ratios': [1.15, 1]})
    for key, lab, c, mk in reps:
        g = X[X.representation == key].sort_values('n'); bold_line(a, g.n, g.colliding_graphs, c, marker=mk, label=lab, ms=5)
    a.set_xlabel('number of nodes $n$ (all connected graphs of the atlas)'); a.set_ylabel('graphs whose signature collides'); a.set_xticks([4, 5, 6, 7])
    a.set_yscale('symlog', linthresh=10); a.set_ylim(-0.5, 700); a.set_yticks([0, 10, 100, 415]); a.set_yticklabels(['0', '10', '100', '415']); a.yaxis.set_minor_formatter(NullFormatter())
    r7 = R[R.n == 7].iloc[0]; vals = [int(r7.classes_split_by_degree_multiset), int(r7.classes_split_by_inside_degree), int(r7.classes_split_by_inside_k2_struct)]; tot = int(r7.raw_collision_classes)
    b.bar([0, 1, 2], vals, color=[OKABE['blue'], OKABE['sky'], OKABE['verm']], edgecolor='black', linewidth=0.8, width=0.62)
    b.axhline(tot, color='black', ls=(0, (3, 2)), lw=1.0)
    b.text(-0.45, tot + 4, f'all {tot} raw collision classes at $n$ = 7', ha='left', va='bottom', fontsize=6.5)
    for x, v in zip([0, 1, 2], vals): b.text(x, v - 5, str(v), ha='center', va='top', fontsize=7, color='white', fontweight='bold')
    b.set_xticks([0, 1, 2]); b.set_xticklabels(['+ degree\nmultiset', 'inside\ndegree', 'inside\nK=2 + struct.'], fontsize=6.6); b.set_ylabel('raw collision classes resolved'); b.set_ylim(0, 200); b.set_xlim(-0.6, 2.6)
    h, l = a.get_legend_handles_labels(); top_legend(fig, h, l, ncol=2)
    reg.save(fig, 'fig_expressivity',
             'Placing the same degree evidence inside the path coordinate system resolves every raw shortest-path collision among the 853 connected seven-node graphs, whereas pooling it globally leaves 25 classes unresolved.',
             'paper_outputs/expressivity_atlas.csv and paper_outputs/expressivity_refinement.csv (scripts/expressivity_atlas.py, all-geodesic features, constant node evidence)',
             'RESULTS_SUMMARY.md Section 8: raw collides for 415/853 graphs at n=7; inside-path K2+struct 0; pooled multiset splits 134/159 classes',
             'fig:expressivity')


def fig_path_regime(D, reg):
    PS, P = D['PS'], D['P']
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 3.5), layout='constrained', gridspec_kw={'width_ratios': [1, 1.45]})
    for ds in TU_ORDER:
        h = np.array(PS[ds]['hist']); cdf = np.cumsum(h)[:16]; d = np.arange(1, 17)
        a.plot(d, cdf * 100, color=EVID_COLOR[EVIDENCE[ds]], lw=1.4, path_effects=[pe.Stroke(linewidth=2.4, foreground='black'), pe.Normal()], zorder=3, alpha=0.95)
    a.axvspan(0.5, 4.5, color='#EEEEEE', zorder=0); a.set_ylim(0, 121); a.text(2.5, 108, '4-layer GNN\nreceptive field', ha='center', va='center', fontsize=6.5, color='#444444')
    a.set_xlabel('shortest-path distance $d$ (one line per dataset)'); a.set_ylabel('node pairs within $d$ hops (%)'); a.set_xlim(0.5, 16.5); a.set_xticks([1, 4, 8, 12, 16]); a.set_yticks([0, 25, 50, 75, 100])
    q = P[(P.suite == 'tu_main') & (P.model_a == 'EPK-GKN') & (P.model_b == 'GIN')].set_index('dataset'); pts = []
    for ds in TU_ORDER:
        x = PS[ds]['frac_dist_gt4'] * 100; r = q.loc[ds]; y = r.mean_paired_improvement * 100; lo = r.corrected_ci95_low * 100; hi = r.corrected_ci95_high * 100; ev = EVIDENCE[ds]
        b.plot([x, x], [lo, hi], color='black', lw=0.9, zorder=2)
        b.plot([x], [y], marker=EVID_MARKER[ev], ms=6.5, color=EVID_COLOR[ev], ls='none', markeredgecolor='black', markeredgewidth=0.8, zorder=4); pts.append((ds, x, y))
    b.axhline(0, color='black', ls='--', lw=0.9, zorder=1)
    b.set_xlabel('node pairs beyond 4 hops (%)'); b.set_ylabel('EPK-GKN $-$ GIN, paired by fold (points)'); b.set_xlim(-12, 106); b.set_ylim(-15.5, 12.5)
    h = [Line2D([], [], marker=EVID_MARKER[e], color=EVID_COLOR[e], ls='none', ms=6, markeredgecolor='black', label=e) for e in EVID_COLOR]
    top_legend(fig, h, [x.get_label() for x in h], ncol=3)
    fig.canvas.draw(); rr = fig.canvas.get_renderer(); placed = []
    P_disp = _line_samples(b)
    cand = []
    for dist in [8, 12, 16, 21, 27, 34, 42, 52, 64]:
        for ang in range(0, 360, 30):
            th = np.deg2rad(ang); dx, dy = dist * np.cos(th), dist * np.sin(th)
            ha = 'left' if dx > 2 else ('right' if dx < -2 else 'center'); va = 'bottom' if dy > 2 else ('top' if dy < -2 else 'center')
            cand.append((dx, dy, ha, va))
    ab = b.get_window_extent(rr)

    def try_order(order_idx):
        placed, made = [], []
        for k in order_idx:
            ds, x, y = pts[k]; ok = False
            for dx, dy, ha, va in cand:
                far = (dx * dx + dy * dy) ** 0.5 > 16
                t = b.annotate(short(ds), (x, y), xytext=(dx, dy), textcoords='offset points', ha=ha, va=va, fontsize=6.2, zorder=6,
                               arrowprops=dict(arrowstyle='-', lw=0.5, color='black', shrinkA=0, shrinkB=3) if far else None)
                bb = t.get_window_extent(rr); pad = 2.0
                def hits(Q): return ((Q[:, 0] > bb.x0 - pad) & (Q[:, 0] < bb.x1 + pad) & (Q[:, 1] > bb.y0 - pad) & (Q[:, 1] < bb.y1 + pad)).any()
                bad = hits(P_disp) or any(bb.overlaps(o) for o in placed) or bb.x0 < ab.x0 + 1 or bb.x1 > ab.x1 - 1 or bb.y0 < ab.y0 + 1 or bb.y1 > ab.y1 - 1
                if not bad: placed.append(bb); made.append(t); ok = True; break
                t.remove()
            if not ok:
                for t in made: t.remove()
                return None
        return made

    rng = np.random.default_rng(0); orders = [list(range(len(pts))), list(np.argsort([x for _, x, _ in pts])), list(np.argsort([-x for _, x, _ in pts]))]
    orders += [list(rng.permutation(len(pts))) for _ in range(60)]
    for o in orders:
        if try_order(o) is not None: break
    else:
        print('  [path_regime] could not place every label without overlap', flush=True)
    reg.save(fig, 'fig_path_regime',
             'EPK-GKN beats 4-layer GIN exactly where most node pairs lie beyond the GNN receptive field and node evidence is sparse (DD, PROTEINS), and loses where every pair is within two hops (IMDB, COLLAB) or attributes are rich (ENZYMES).',
             'paper_outputs/dataset_path_stats.json (exact all-pairs shortest-path distributions) and paper_outputs/paired_comparisons.csv (EPK-GKN vs GIN, tu_main)',
             'RESULTS_SUMMARY.md Section 1 insight: complementary strength profile; EPK significantly better than all GNNs on DD, worse than GIN on ENZYMES/IMDB-B/COLLAB/REDDIT-M5K',
             'fig:path-regime')


def fig_perturbation(D, reg):
    A = D['A']; datasets = [('MUTAG', OKABE['blue'], 'o'), ('IMDB-BINARY', OKABE['verm'], 'D')]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.3), layout='constrained')
    for ax, (model, col, xl) in zip((a, b), [('EPK-edge-drop', 'sweep_edge_drop_prob', 'edge-drop probability'), ('EPK-feature-noise', 'sweep_feature_noise_std', 'feature-noise standard deviation')]):
        for ds, c, mk in datasets:
            g = A[(A.suite == 'perturbation') & (A.model == model) & (A.dataset == ds)]; levels = sorted(g[col].unique()); means, half = [], []
            for lv in levels:
                v = g[np.isclose(g[col], lv)].test_metric.to_numpy() * 100; m, h = fold_ci_band(v); means.append(m); half.append(h)
            means, half = np.array(means), np.array(half)
            ax.fill_between(levels, means - half, means + half, color=c, alpha=0.16, lw=0, zorder=1); bold_line(ax, levels, means, c, marker=mk, label=short(ds), ms=4.5)
        ax.set_xlabel(xl); ax.set_ylim(55, 95)
    a.set_ylabel('EPK-GKN test accuracy (%)'); a.set_xticks([0, 0.1, 0.2, 0.3, 0.5]); a.set_xticklabels(['0', '.1', '.2', '.3', '.5']); b.set_xticks([0, 0.1, 0.25, 0.5]); b.set_xticklabels(['0', '.1', '.25', '.5'])
    h, l = a.get_legend_handles_labels(); top_legend(fig, h, l, ncol=2)
    reg.save(fig, 'fig_perturbation',
             'Sparse molecules are brittle to edge deletion because it reroutes shortest paths, whereas dense social graphs are barely affected, and feature noise instead hurts the graphs whose only evidence is the degree.',
             'paper_outputs/all_runs.csv (suite=perturbation; EPK-GKN only, 10-fold means with 95% t bands)',
             'RESULTS_SUMMARY.md Section 6: MUTAG loses 8.5 points at 10% edge drop, IMDB-B loses 2 points at 50%; feature noise costs IMDB-B 10 points',
             'fig:perturbation')


def fig_modern_seeds(D, reg):
    A = D['A']; models = ['HSP-GKN-reimpl', 'EPK-GKN', 'GIN', 'PNA', 'GraphGPS']
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.4), layout='constrained'); rng = np.random.default_rng(1)
    for ax, ds, scale, yl in [(a, 'ZINC', 1.0, 'test MAE (lower is better)'), (b, 'ogbg-molhiv', 100.0, 'test ROC-AUC (%)')]:
        for i, m in enumerate(models):
            v = A[(A.suite == 'modern_main') & (A.dataset == ds) & (A.model == m)].test_metric.to_numpy() * scale
            ax.plot([i - 0.28, i + 0.28], [v.mean(), v.mean()], color='black', lw=1.6, zorder=3)
            ax.scatter(i + rng.uniform(-0.16, 0.16, len(v)), v, s=30, marker=MODEL_MARKER[m], color=MODEL_COLOR[m], edgecolor='black', linewidth=0.7, zorder=4)
        ax.set_xticks(range(len(models))); ax.set_xticklabels([MODEL_LABEL[m] for m in models], fontsize=6.8); ax.set_ylabel(yl); ax.set_xlim(-0.6, len(models) - 0.4)
    for ax, ds in [(a, 'ZINC'), (b, 'ogbg-molhiv')]: corner_label(ax, ds, fig)
    h = [Line2D([], [], color='black', lw=1.6, label='seed mean'), Line2D([], [], marker='o', color='white', ls='none', ms=5, markeredgecolor='black', label='one training seed (fixed official split)')]
    top_legend(fig, h, [x.get_label() for x in h], ncol=2)
    reg.save(fig, 'fig_modern_seeds',
             'Beyond TUDataset the picture is unchanged: EPK-GKN improves on HSP-GKN on all five ZINC seeds yet trails GIN, and on ogbg-molhiv all five models lie within seed noise of each other.',
             'paper_outputs/all_runs.csv (suite=modern_main; one point per training seed on the fixed official split, bar = seed mean)',
             'RESULTS_SUMMARY.md Section 9: ZINC MAE GIN 0.326 < EPK 0.420 < HSP 0.480 (5/5 seeds); molhiv all within one seed-std; PNA unstable on ZINC',
             'fig:modern-seeds')


def fig_scaling(D, reg):
    SC = D['SC']; g = SC[SC.axis == 'graph_size_density']
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.5), layout='constrained', gridspec_kw={'width_ratios': [1.25, 1]})
    dens_col = {0.01: OKABE['sky'], 0.05: OKABE['blue'], 0.1: OKABE['purple']}
    for dens, c in dens_col.items():
        for model, ls, mk in [('HSP', (0, (4, 2)), 'o'), ('EPK', '-', 'D')]:
            s = g[(g.model == model) & np.isclose(g.density, dens)].sort_values('n'); bold_line(a, s.n, s.seconds, c, ls=ls, marker=mk, ms=4, label=f'{model}, density {dens:g}')
    a.set_xscale('log'); a.set_yscale('log'); a.set_xlabel('nodes per graph'); a.set_ylabel('feature construction time (s)')
    a.set_xticks([50, 100, 200, 400, 800]); a.set_xticklabels(['50', '100', '200', '400', '800']); a.xaxis.set_minor_formatter(NullFormatter()); a.yaxis.set_minor_formatter(NullFormatter())
    for dens in dens_col:
        hh = g[(g.model == 'HSP') & np.isclose(g.density, dens)].sort_values('n'); ee = g[(g.model == 'EPK') & np.isclose(g.density, dens)].sort_values('n')
        bold_line(b, hh.n.to_numpy(), ee.seconds.to_numpy() / hh.seconds.to_numpy(), dens_col[dens], marker='D', ms=4)
    b.axhline(1.0, color='black', ls='--', lw=0.9); b.set_xscale('log'); b.set_xlabel('nodes per graph'); b.set_ylabel('EPK / HSP construction-time ratio'); b.set_ylim(0.9, 1.4)
    b.set_xticks([50, 100, 200, 400, 800]); b.set_xticklabels(['50', '100', '200', '400', '800']); b.xaxis.set_minor_formatter(NullFormatter())
    h, l = a.get_legend_handles_labels(); top_legend(fig, h, l, ncol=3)
    reg.save(fig, 'fig_scaling',
             'Enrichment adds at most 25\\% to shortest-path feature construction at every graph size and density, so EPK-GKN inherits HSP-GKN\'s scaling rather than worsening it.',
             'paper_outputs/synthetic_scaling.csv (scripts/benchmark_scaling.py; G(n,p) graphs, representative paths, cutoff 8, single CPU core)',
             'RESULTS_SUMMARY.md Section 7: EPK/HSP construction-time ratio 1.05-1.25 across n=50..800 and densities 0.01..0.1',
             'fig:scaling')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default='.'); ap.add_argument('--only', default=''); args = ap.parse_args()
    root = Path(args.root).resolve(); out = root / 'paper_outputs' / 'figures'; out.mkdir(parents=True, exist_ok=True)
    D = load(root); reg = Registry(out, root / 'paper_outputs' / 'tex' / 'figures.tex')
    figs = [fig_paired_forest, fig_path_regime, fig_placement_ladder, fig_degradation, fig_ablation_matrix, fig_convergence, fig_cost_accuracy, fig_expressivity, fig_perturbation, fig_modern_seeds, fig_scaling]
    for f in figs:
        if args.only and args.only not in f.__name__: continue
        f(D, reg)
    reg.write_tex()
    print(f'[figures] wrote {len(reg.entries)} figures to {out} and {reg.tex_path}')
    if reg.failures:
        print('[figures] LAYOUT VIOLATIONS in:', [n for n, _ in reg.failures]); sys.exit(1)


if __name__ == '__main__':
    main()
