#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, t as student_t


def bootstrap_ci(x, n_boot=10000, seed=0):
    x=np.asarray(x,dtype=float); x=x[np.isfinite(x)]
    if len(x)==0: return (np.nan,np.nan)
    if len(x)==1: return (float(x[0]),float(x[0]))
    rng=np.random.default_rng(seed)
    means=np.empty(n_boot)
    for i in range(n_boot): means[i]=rng.choice(x,size=len(x),replace=True).mean()
    return tuple(np.quantile(means,[0.025,0.975]))


def holm(pvals):
    arr=np.asarray(pvals,float)
    if len(arr)==0: return arr
    order=np.argsort(arr); out=np.empty_like(arr); m=len(arr); running=0.
    for rank,idx in enumerate(order):
        val=min(1.,(m-rank)*arr[idx]); running=max(running,val); out[idx]=running
    return out


def canonical_improvement(metric, a, b):
    d=np.asarray(a,float)-np.asarray(b,float)
    return -d if metric=='mae' else d


def paired_units(m: pd.DataFrame, metric: str):
    # With outer CV, average repeated seeds inside each fold and use fold-wise paired differences.
    # CV folds share training examples, so we deliberately do NOT call these statistically independent.
    # For fixed-split datasets, repeated seeds are the paired replication unit.
    m=m.copy(); m['diff']=canonical_improvement(metric,m.test_metric_a,m.test_metric_b)
    if m['fold'].nunique()>1:
        return m.groupby('fold')['diff'].mean().to_numpy(float), 'outer_fold'
    return m.groupby('seed')['diff'].mean().to_numpy(float), 'seed'


def corrected_resampled_t(units, k_folds=10):
    """Nadeau-Bengio-style corrected resampled t-test for k-fold CV differences.

    Uses Var(mean d) ~= (1/n + n_test/n_train) s^2 with n_test/n_train=1/(k-1).
    This is more conservative than treating overlapping CV folds as independent.
    Returns t, two-sided p, and a corrected 95% CI for the mean difference.
    """
    x=np.asarray(units,dtype=float); x=x[np.isfinite(x)]
    n=len(x)
    if n < 2:
        return (np.nan,np.nan,np.nan,np.nan)
    mean=float(np.mean(x)); s=float(np.std(x,ddof=1))
    ratio=1.0/max(k_folds-1,1)
    se=float(np.sqrt((1.0/n + ratio) * s*s))
    if se == 0:
        return (np.inf if mean else 0.0, 0.0 if mean else 1.0, mean, mean)
    tstat=mean/se; df=n-1
    p=float(2*student_t.sf(abs(tstat),df))
    crit=float(student_t.ppf(0.975,df))
    return (float(tstat),p,mean-crit*se,mean+crit*se)


def comparison_pairs(suite, models):
    models=set(map(str,models)); pairs=[]
    preferred=[('EPK-GKN','HSP-GKN-reimpl'),('InsidePath-EPK','Raw-HSP')]
    for a,b in preferred:
        if a in models and b in models: pairs.append((a,b))
    if suite=='feature_degradation':
        for stem in ['under-degradation','constant','degree']:
            a=f'EPK-{stem}'; b=f'HSP-{stem}'
            if a in models and b in models: pairs.append((a,b))
    if suite=='placement' and 'InsidePath-EPK' in models:
        for b in ['PostPool-Enrichment','LengthOnly-Enrichment','PositionShuffle-Enrichment']:
            if b in models: pairs.append(('InsidePath-EPK',b))
    # Main controlled suites: compare EPK to every other comparator as an auxiliary table.
    if suite in {'tu_main','modern_main','efficiency'} and 'EPK-GKN' in models:
        for b in sorted(models-{'EPK-GKN'}):
            if ('EPK-GKN',b) not in pairs: pairs.append(('EPK-GKN',b))
    return pairs


def convergence_summary(root: Path, out: Path):
    rows=[]
    for p in (root/'results'/'convergence').glob('*.json'):
        try: d=json.loads(p.read_text())
        except Exception: continue
        if d.get('status')!='ok' or not d.get('history'): continue
        hist=d['history']; metric=d['metric']; vals=np.asarray([h['val'] for h in hist],float)
        finite=np.isfinite(vals)
        if not finite.any(): continue
        if metric=='mae':
            best=float(np.nanmin(vals)); threshold=best*1.05
            meet=np.where(vals<=threshold)[0]
        else:
            best=float(np.nanmax(vals)); threshold=best*0.95
            meet=np.where(vals>=threshold)[0]
        first=int(meet[0]) if len(meet) else int(np.nanargmin(vals) if metric=='mae' else np.nanargmax(vals))
        besti=int(np.nanargmin(vals) if metric=='mae' else np.nanargmax(vals))
        rows.append({
            'dataset':d['dataset'],'model':d['model'],'fold':d['fold'],'seed':d['seed'],'metric':metric,
            'best_val':best,'threshold_95pct':threshold,'epoch_to_95pct':int(hist[first]['epoch']),
            'seconds_to_95pct':float(hist[first].get('elapsed_seconds',np.nan)),
            'best_epoch_from_history':int(hist[besti]['epoch']),
            'seconds_to_best':float(hist[besti].get('elapsed_seconds',np.nan)),
            'test_metric':d['test_metric'],'train_seconds':d['train_seconds'],'epochs_ran':d.get('epochs_ran',len(hist)),
        })
    if rows:
        df=pd.DataFrame(rows); df.to_csv(out/'convergence_runs.csv',index=False)
        df.groupby(['dataset','model','metric']).agg(
            epoch_to_95pct_mean=('epoch_to_95pct','mean'),seconds_to_95pct_mean=('seconds_to_95pct','mean'),
            seconds_to_best_mean=('seconds_to_best','mean'),best_epoch_mean=('best_epoch_from_history','mean'),
            test_mean=('test_metric','mean'),test_std=('test_metric','std'),n=('test_metric','count')
        ).reset_index().to_csv(out/'convergence_summary.csv',index=False)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',default='.'); args=ap.parse_args()
    root=Path(args.root).resolve(); rows=[]; errors=[]
    fields=['suite','dataset','model','kind','fold','seed','metric','test_metric','val_metric','best_epoch','epochs_ran',
            'preprocess_seconds_sum','cache_access_seconds','cache_hit','train_seconds','inference_seconds','param_count',
            'rss_delta_bytes','peak_rss_bytes','gpu_peak_bytes','feature_cache_bytes','wall_seconds','num_graphs',
            'num_train_graphs','num_val_graphs','num_test_graphs']
    for p in (root/'results').glob('*/*.json'):
        try: d=json.loads(p.read_text())
        except Exception as e:
            errors.append({'file':str(p),'error':repr(e)}); continue
        if d.get('status')!='ok':
            errors.append({'file':str(p),'error':d.get('error','unknown')}); continue
        sw=d.get('sweep',{}) or {}
        row={k:d.get(k) for k in fields}; row.update({f'sweep_{k}':v for k,v in sw.items()}); row['file']=str(p)
        rows.append(row)
    out=root/'paper_outputs'; out.mkdir(exist_ok=True)
    pd.DataFrame(errors).to_csv(out/'failed_runs.csv',index=False)
    df=pd.DataFrame(rows); df.to_csv(out/'all_runs.csv',index=False)
    if len(df)==0:
        print('No completed results yet.'); return
    sweep_cols=[c for c in df.columns if c.startswith('sweep_')]
    group_cols=['suite','dataset','model','metric']+sweep_cols
    summary=df.groupby(group_cols,dropna=False)['test_metric'].agg(['mean','std','count']).reset_index()
    summary.to_csv(out/'summary.csv',index=False)

    pair_rows=[]
    for suite,g in df.groupby('suite'):
        for a_name,b_name in comparison_pairs(suite,g.model.unique()):
            a=g[g.model==a_name].copy(); b=g[g.model==b_name].copy()
            common_sweeps=[c for c in sweep_cols if c in a.columns and c in b.columns and (a[c].notna().any() or b[c].notna().any())]
            keys=['dataset','fold','seed']+common_sweeps
            merged=a.merge(b,on=keys,suffixes=('_a','_b'))
            for keyvals,m in merged.groupby(['dataset']+common_sweeps,dropna=False):
                if not isinstance(keyvals,tuple): keyvals=(keyvals,)
                dataset=keyvals[0]; metric=str(m.metric_a.iloc[0])
                units,unit_name=paired_units(m,metric)
                units=units[np.isfinite(units)]
                lo,hi=bootstrap_ci(units)
                try: p=float(wilcoxon(units).pvalue) if len(units)>1 and np.any(units!=0) else 1.0
                except Exception: p=np.nan
                corrected_t=corrected_p=corrected_lo=corrected_hi=np.nan
                if unit_name=='outer_fold':
                    corrected_t,corrected_p,corrected_lo,corrected_hi=corrected_resampled_t(units, k_folds=max(int(m['fold'].nunique()),2))
                row={'suite':suite,'dataset':dataset,'model_a':a_name,'model_b':b_name,'metric':metric,
                     'paired_unit':unit_name,'n_units':len(units),'mean_paired_improvement':float(np.mean(units)) if len(units) else np.nan,
                     'bootstrap_ci95_low':lo,'bootstrap_ci95_high':hi,'wilcoxon_p':p,
                     'corrected_t':corrected_t,'corrected_t_p':corrected_p,
                     'corrected_ci95_low':corrected_lo,'corrected_ci95_high':corrected_hi,
                     'wins':int((units>0).sum()),'ties':int((np.abs(units)<=1e-12).sum()),'losses':int((units<0).sum())}
                for c,v in zip(common_sweeps,keyvals[1:]): row[c]=v
                pair_rows.append(row)
    pairs=pd.DataFrame(pair_rows)
    if len(pairs):
        pairs['holm_p']=np.nan
        for suite,idx in pairs.groupby('suite').groups.items():
            pairs.loc[idx,'holm_p']=holm(pairs.loc[idx,'wilcoxon_p'].fillna(1.0).to_numpy())
        pairs.to_csv(out/'paired_comparisons.csv',index=False)
        mainpair=pairs[((pairs.model_a=='EPK-GKN')&(pairs.model_b=='HSP-GKN-reimpl'))|((pairs.model_a=='InsidePath-EPK')&(pairs.model_b=='Raw-HSP'))]
        mainpair.to_csv(out/'paired_epk_vs_hsp.csv',index=False)

    # Efficiency derived table.
    eff=df[df.suite=='efficiency'].copy()
    if len(eff):
        eff['train_seconds_per_epoch']=eff.train_seconds/eff.epochs_ran.clip(lower=1)
        eff['inference_ms_per_test_graph']=1000*eff.inference_seconds/eff.num_test_graphs.clip(lower=1)
        eff.to_csv(out/'efficiency_runs.csv',index=False)
        eff.groupby(['dataset','model']).agg(
            preprocess_seconds=('preprocess_seconds_sum','mean'),train_seconds=('train_seconds','mean'),
            train_seconds_per_epoch=('train_seconds_per_epoch','mean'),inference_ms_per_test_graph=('inference_ms_per_test_graph','mean'),
            peak_rss_bytes=('peak_rss_bytes','mean'),gpu_peak_bytes=('gpu_peak_bytes','mean'),
            feature_cache_bytes=('feature_cache_bytes','mean'),param_count=('param_count','mean')
        ).reset_index().to_csv(out/'efficiency_table.csv',index=False)

    convergence_summary(root,out)
    print(f'Wrote {out/"all_runs.csv"}, summaries, paired statistics, convergence, and efficiency tables.')

if __name__=='__main__': main()
