#!/usr/bin/env python3
"""Render manuscript-facing LaTeX tables (booktabs) from paper_outputs/*.csv.

Re-runnable: execute after scripts/aggregate.py.  Writes paper_outputs/tex/*.tex and
paper_outputs/results_digest.md (machine-derived key numbers used in the results text).
Metrics are reported as mean +- std over outer folds (TU) or training seeds (fixed-split);
paired columns use fold/seed-wise differences with the Nadeau-Bengio corrected 95% CI
(TU 10-fold) or the bootstrap CI (fixed split), matching scripts/aggregate.py.
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd

TU_ORDER = ['MUTAG', 'PTC_MR', 'BZR', 'NCI1', 'ENZYMES', 'PROTEINS', 'DD', 'IMDB-BINARY', 'IMDB-MULTI', 'COLLAB', 'REDDIT-BINARY', 'REDDIT-MULTI-5K']
MODEL_LABEL = {'HSP-GKN-reimpl': 'HSP-GKN (ctrl.)', 'EPK-GKN': 'EPK-GKN', 'GIN': 'GIN', 'PNA': 'PNA', 'GraphGPS': 'GraphGPS',
               'Raw-HSP': 'Raw HSP', 'PostPool-Enrichment': 'Post-pool', 'LengthOnly-Enrichment': 'Length-only',
               'PositionShuffle-Enrichment': 'Position-shuffle', 'InsidePath-EPK': 'Inside-path (EPK)'}


def esc(s: str) -> str:
    return str(s).replace('_', '\\_').replace('%', '\\%')


def fmt_ms(mean, std, scale=100.0, d=1):
    if mean is None or (isinstance(mean, float) and math.isnan(mean)): return '--'
    if std is None or (isinstance(std, float) and math.isnan(std)): return f'{mean*scale:.{d}f}'
    return f'{mean*scale:.{d}f}$\\pm${std*scale:.{d}f}'


def fmt_delta(row, scale=100.0, d=1):
    if row is None: return '--'
    m = row['mean_paired_improvement'] * scale
    lo, hi = row.get('corrected_ci95_low', np.nan), row.get('corrected_ci95_high', np.nan)
    if isinstance(lo, float) and math.isnan(lo):
        lo, hi = row['bootstrap_ci95_low'], row['bootstrap_ci95_high']
    s = f'{m:+.{d}f} [{lo*scale:+.{d}f}, {hi*scale:+.{d}f}]'
    p = row.get('corrected_t_p', np.nan)
    if isinstance(p, float) and math.isnan(p): p = row.get('wilcoxon_p', np.nan)
    if not (isinstance(p, float) and math.isnan(p)) and p < 0.05: s = '\\textbf{' + s + '}'
    return s + f" ({int(row['wins'])}/{int(row['ties'])}/{int(row['losses'])})"


def table(cols, rows, caption, label, align=None, notes=None):
    align = align or ('l' + 'c' * (len(cols) - 1))
    out = ['\\begin{table}[t]', '\\centering', '\\small', f'\\caption{{{caption}}}', f'\\label{{{label}}}',
           '\\resizebox{\\linewidth}{!}{%', f'\\begin{{tabular}}{{{align}}}', '\\toprule',
           ' & '.join(cols) + ' \\\\', '\\midrule']
    for r in rows:
        if r == 'MIDRULE': out.append('\\midrule'); continue
        out.append(' & '.join(r) + ' \\\\')
    out += ['\\bottomrule', '\\end{tabular}}']
    if notes: out.append('\\par\\smallskip\\footnotesize ' + notes)
    out.append('\\end{table}')
    return '\n'.join(out) + '\n'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default='.'); args = ap.parse_args()
    root = Path(args.root).resolve(); po = root / 'paper_outputs'; tex = po / 'tex'; tex.mkdir(exist_ok=True)
    S = pd.read_csv(po / 'summary.csv'); P = pd.read_csv(po / 'paired_comparisons.csv'); A = pd.read_csv(po / 'all_runs.csv')
    digest = {}

    def pair(suite, ds, a, b, sweep=None):
        q = P[(P.suite == suite) & (P.dataset == ds) & (P.model_a == a) & (P.model_b == b)]
        if sweep is not None:
            col, val = sweep; q = q[np.isclose(q[col], val)]
        return None if q.empty else q.iloc[0]

    # ---------- Table 1: controlled TU comparison ----------
    s = S[S.suite == 'tu_main']
    models = ['HSP-GKN-reimpl', 'EPK-GKN', 'GIN', 'PNA', 'GraphGPS']
    rows = []
    for ds in TU_ORDER:
        r = [esc(ds)]
        for m in models:
            g = s[(s.dataset == ds) & (s.model == m)]
            r.append(fmt_ms(g['mean'].iloc[0], g['std'].iloc[0]) + ('' if g.empty or int(g['count'].iloc[0]) == 10 else f'$^{{({int(g["count"].iloc[0])})}}$') if not g.empty else '--')
        r.append(fmt_delta(pair('tu_main', ds, 'EPK-GKN', 'HSP-GKN-reimpl')))
        rows.append(r)
    notes = ('Accuracy (\\%), mean$\\pm$std over 10 stratified outer folds with an inner 10\\% validation split; HSP-GKN and EPK-GKN share splits, cutoffs, '
             'template budgets and a matched 2$\\times$2 optimisation grid. Last column: fold-wise paired difference EPK$-$HSP with a Nadeau--Bengio corrected 95\\% CI '
             'and wins/ties/losses; bold = corrected-$t$ $p<0.05$. Superscript $(k)$ marks incomplete fold counts. '
             'All models use random mini-batches.')
    (tex / 'tab_tu_main.tex').write_text(table(['Dataset'] + [MODEL_LABEL[m] for m in models] + ['EPK $-$ HSP [95\\% CI] (W/T/L)'], rows,
                                              'Controlled 10-fold comparison on TUDatasets.', 'tab:tu-main', notes=notes))
    pr = P[(P.suite == 'tu_main') & (P.model_a == 'EPK-GKN') & (P.model_b == 'HSP-GKN-reimpl')]
    digest['tu_main_epk_vs_hsp'] = {r.dataset: {'delta_pts': round(r.mean_paired_improvement * 100, 2), 'corrected_p': round(r.corrected_t_p, 4), 'wtl': f'{int(r.wins)}/{int(r.ties)}/{int(r.losses)}'} for r in pr.itertuples()}

    # ---------- Table 2: modern fixed-split benchmarks ----------
    s = S[S.suite == 'modern_main']; rows = []
    for ds, metric, scale, d in [('ogbg-molhiv', 'ROC-AUC', 100, 1), ('ZINC', 'MAE', 1, 3)]:
        r = [esc(ds) + f' ({metric})']
        for m in models:
            g = s[(s.dataset == ds) & (s.model == m)]
            r.append((fmt_ms(g['mean'].iloc[0], g['std'].iloc[0], scale, d) + ('' if int(g['count'].iloc[0]) == 5 else f'$^{{({int(g["count"].iloc[0])})}}$')) if not g.empty else '--')
        r.append(fmt_delta(pair('modern_main', ds, 'EPK-GKN', 'HSP-GKN-reimpl'), scale, d))
        rows.append(r)
    (tex / 'tab_modern.tex').write_text(table(['Benchmark'] + [MODEL_LABEL[m] for m in models] + ['EPK $-$ HSP [95\\% CI] (W/T/L)'], rows,
                                             'Fixed-split benchmarks beyond TUDataset (5 training seeds; official OGB split for ogbg-molhiv, standard PyG subset split for ZINC).',
                                             'tab:modern', notes='Mean$\\pm$std over 5 seeds. Paired column uses seed-wise differences with a bootstrap 95\\% CI (MAE: sign flipped so positive = EPK better).'))

    # ---------- Table 3: placement ----------
    s = S[S.suite == 'placement']; variants = ['Raw-HSP', 'PostPool-Enrichment', 'LengthOnly-Enrichment', 'PositionShuffle-Enrichment', 'InsidePath-EPK']
    rows = []
    for ds in ['MUTAG', 'ENZYMES', 'IMDB-BINARY', 'IMDB-MULTI', 'REDDIT-BINARY', 'REDDIT-MULTI-5K']:
        r = [esc(ds)]
        for m in variants:
            g = s[(s.dataset == ds) & (s.model == m)]; r.append(fmt_ms(g['mean'].iloc[0], g['std'].iloc[0]) if not g.empty else '--')
        for b in ['Raw-HSP', 'PostPool-Enrichment', 'LengthOnly-Enrichment', 'PositionShuffle-Enrichment']:
            r.append(fmt_delta(pair('placement', ds, 'InsidePath-EPK', b)))
        rows.append(r)
    cols = ['Dataset'] + [MODEL_LABEL[m] for m in variants] + ['vs. raw', 'vs. post-pool', 'vs. length-only', 'vs. shuffle']
    (tex / 'tab_placement.tex').write_text(table(cols, rows, 'Where does the enriched evidence enter? Inside-path placement versus post-pooling, length-only and position-shuffled controls (10-fold accuracy, \\%).',
                                                'tab:placement', notes='Same enriched node signal ($K{=}2$ propagation + degree/core/clustering) in every enriched variant; only its placement relative to the shortest-path coordinate system differs. Paired columns: inside-path minus control, corrected 95\\% CI, W/T/L; bold = $p<0.05$.'))
    digest['placement_inside_vs'] = {f'{r.dataset} vs {r.model_b}': round(r.mean_paired_improvement * 100, 2) for r in P[P.suite == 'placement'].itertuples()}

    # ---------- Table 4: feature degradation ----------
    s = S[S.suite == 'feature_degradation']; keeps = [1.0, 0.75, 0.5, 0.25, 0.0]; rows = []
    for ds in ['MUTAG', 'BZR', 'ENZYMES', 'PROTEINS']:
        for m, lab in [('HSP-under-degradation', 'HSP'), ('EPK-under-degradation', 'EPK')]:
            r = [esc(ds) if lab == 'HSP' else '', lab]
            for k in keeps:
                g = s[(s.dataset == ds) & (s.model == m) & np.isclose(s.sweep_evidence_keep_prob, k)]; r.append(fmt_ms(g['mean'].iloc[0], g['std'].iloc[0]) if not g.empty else '--')
            for m2 in [('EPK-constant' if lab == 'EPK' else 'HSP-constant'), ('EPK-degree' if lab == 'EPK' else 'HSP-degree')]:
                g = s[(s.dataset == ds) & (s.model == m2)]; r.append(fmt_ms(g['mean'].iloc[0], g['std'].iloc[0]) if not g.empty else '--')
            rows.append(r)
        r = ['', '$\\Delta$']
        for k in keeps: r.append(fmt_delta(pair('feature_degradation', ds, 'EPK-under-degradation', 'HSP-under-degradation', ('sweep_evidence_keep_prob', k))).split(' (')[0])
        r.append(fmt_delta(pair('feature_degradation', ds, 'EPK-constant', 'HSP-constant')).split(' (')[0]); r.append(fmt_delta(pair('feature_degradation', ds, 'EPK-degree', 'HSP-degree')).split(' (')[0])
        rows.append(r); rows.append('MIDRULE')
    rows = rows[:-1]
    (tex / 'tab_feature_degradation.tex').write_text(table(['Dataset', 'Model'] + [f'keep {k:g}' for k in keeps] + ['constant', 'degree-only'], rows,
                                                          'Controlled evidence degradation: accuracy (\\%) as raw node evidence is masked (keep fraction), replaced by a constant, or by normalised degree.',
                                                          'tab:degradation', notes='Masking is deterministic per graph and identical for HSP and EPK. $\\Delta$ rows: fold-wise paired EPK$-$HSP with corrected 95\\% CI; bold = $p<0.05$. keep 0 removes all raw evidence, so HSP reduces to path counts alone.'))

    # ---------- Table 5: ablations (delta vs Raw) ----------
    order = ['Raw', 'K1', 'K2', 'Degree', 'Core', 'Clustering', 'AllStruct', 'K2+Struct', 'K2+Struct+Sq']
    ab = A[A.suite == 'ablations']; raw = ab[ab.model == 'Raw'].set_index(['dataset', 'fold']).test_metric; rows = []
    for ds in ['MUTAG', 'PTC_MR', 'BZR', 'ENZYMES', 'IMDB-BINARY', 'IMDB-MULTI']:
        g = S[(S.suite == 'ablations') & (S.dataset == ds) & (S.model == 'Raw')]; r = [esc(ds), fmt_ms(g['mean'].iloc[0], g['std'].iloc[0])]
        for m in order[1:]:
            x = ab[(ab.model == m) & (ab.dataset == ds)].set_index(['dataset', 'fold']).test_metric; d = (x - raw).dropna()
            r.append(f'{d.mean()*100:+.1f} ({int((d>0).sum())}/{int((d<0).sum())})' if len(d) else '--')
        rows.append(r)
    (tex / 'tab_ablations.tex').write_text(table(['Dataset', 'Raw (\\%)'] + [esc(m) for m in order[1:]], rows,
                                                'Component ablation: fold-wise change in accuracy (points) relative to the raw shortest-path representation (wins/losses over 10 folds).',
                                                'tab:ablations', notes='K$k$: $k$-step normalised-adjacency propagation only; Degree/Core/Clustering: single structural channel; AllStruct: all three; K2+Struct is the EPK-GKN configuration; +Sq adds coordinate-wise squares. Fixed cutoff 10 and a shared 2-point learning-rate grid.'))

    # ---------- Table 6: convergence ----------
    c = pd.read_csv(po / 'convergence_summary.csv'); rows = []
    for ds in ['MUTAG', 'ENZYMES', 'IMDB-BINARY', 'REDDIT-BINARY']:
        for m in ['HSP-GKN-reimpl', 'EPK-GKN']:
            g = c[(c.dataset == ds) & (c.model == m)].iloc[0]
            rows.append([esc(ds) if m.startswith('HSP') else '', MODEL_LABEL[m], f'{g.epoch_to_95pct_mean:.1f}', f'{g.seconds_to_95pct_mean:.2f}', f'{g.best_epoch_mean:.1f}', f'{g.seconds_to_best_mean:.2f}', fmt_ms(g.test_mean, g.test_std)])
    (tex / 'tab_convergence.tex').write_text(table(['Dataset', 'Model', 'Epochs to 95\\%', 'Sec. to 95\\%', 'Best epoch', 'Sec. to best', 'Test acc. (\\%)'], rows,
                                                  'Convergence under an identical optimiser and no early stopping (500 epochs): epochs/seconds until validation reaches 95\\% of its best value, and until the best value.',
                                                  'tab:convergence', notes='Means over 10 folds; wall-clock on one RTX 8000 with cached features.'))

    # ---------- Table 7: efficiency ----------
    e = pd.read_csv(po / 'efficiency_runs.csv'); rows = []
    for ds in ['MUTAG', 'ENZYMES', 'IMDB-BINARY', 'REDDIT-BINARY', 'ZINC', 'ogbg-molhiv']:
        first = True
        for m in ['HSP-GKN-reimpl', 'EPK-GKN', 'GIN', 'GraphGPS']:
            g = e[(e.dataset == ds) & (e.model == m)]
            if g.empty: rows.append([esc(ds) if first else '', MODEL_LABEL[m], '--', '--', '--', '--', '--', '--']); first = False; continue
            g = g.iloc[0]
            rows.append([esc(ds) if first else '', MODEL_LABEL[m], f'{g.preprocess_seconds_sum:.1f}', f'{g.train_seconds_per_epoch*1000:.0f}', f'{g.inference_ms_per_test_graph*1000:.0f}',
                         f'{g.peak_rss_bytes/2**30:.2f}', f'{g.gpu_peak_bytes/2**20:.0f}', f'{g.feature_cache_bytes/2**20:.1f}' if g.feature_cache_bytes else '--'])
            first = False
        rows.append('MIDRULE')
    rows = rows[:-1]
    (tex / 'tab_efficiency.tex').write_text(table(['Dataset', 'Model', 'Preproc. (s)', 'Train (ms/epoch)', 'Infer. ($\\mu$s/graph)', 'Peak RSS (GB)', 'Peak GPU (MB)', 'Cache (MB)'], rows,
                                                 'Resource cost measured in isolated single-process runs (fresh feature/positional-encoding caches, 50 epochs).', 'tab:efficiency',
                                                 notes='Preprocessing = shortest-path feature construction (HSP/EPK) or Laplacian PE (GraphGPS), single CPU core; GIN needs none.'))

    # ---------- Table 8: expressivity atlas ----------
    x = pd.read_csv(po / 'expressivity_atlas.csv'); rf = pd.read_csv(po / 'expressivity_refinement.csv'); rows = []
    for n in sorted(x.n.unique()):
        g = x[x.n == n].set_index('representation'); r = [str(n), str(int(g.loc['raw', 'graphs']))]
        for rep in ['raw', 'raw_plus_degree_multiset', 'inside_degree', 'inside_k2_struct']:
            r.append(f"{int(g.loc[rep, 'colliding_graphs'])} ({g.loc[rep, 'unique_fraction']*100:.1f}\\%)")
        q = rf[rf.n == n].iloc[0]; r += [str(int(q.raw_collision_classes)), str(int(q.classes_split_by_degree_multiset)), str(int(q.classes_split_by_inside_degree)), str(int(q.classes_split_by_inside_k2_struct))]
        rows.append(r)
    (tex / 'tab_expressivity.tex').write_text(table(['$n$', 'Graphs', 'Raw', '+degree multiset', 'Inside degree', 'Inside K2+struct', 'Raw classes', 'split by multiset', 'split by inside deg.', 'split by inside K2+struct'], rows,
                                                   'Distinguishability audit on all connected graphs of the NetworkX atlas: colliding graphs (unique fraction) per representation, and how many raw collision classes each enrichment splits.',
                                                   'tab:expressivity', notes='All-geodesic path counts with constant node evidence, so raw features depend on distances alone; a globally pooled degree multiset is the post-pooling control.'))

    (po / 'results_digest.json').write_text(json.dumps(digest, indent=2, default=str))
    print('wrote', sorted(p.name for p in tex.glob('*.tex')))


if __name__ == '__main__':
    main()
