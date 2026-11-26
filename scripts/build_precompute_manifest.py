#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import yaml


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    ap.add_argument('--manifest-dir', default='manifests')
    ap.add_argument('--out', default='manifests/precompute/features.jsonl')
    args=ap.parse_args()
    root=Path(args.root).resolve(); sys.path.insert(0,str(root/'src'))
    from epkgkn.runner import _feature_spec

    seen=set(); rows=[]
    manifest_dir=root/args.manifest_dir
    for mp in sorted(manifest_dir.glob('*.jsonl')):
        for line in mp.read_text().splitlines():
            if not line.strip(): continue
            row=json.loads(line)
            cfg_path=root/row['suite_config']
            cfg=yaml.safe_load(cfg_path.read_text())
            job=cfg['jobs'][int(row['job_index'])]
            dataset=row['dataset']; seed=int(row['seed'])
            sweep=json.loads(row.get('sweep_json','{}') or '{}')
            if job['kind']=='kernel':
                # The efficiency suite intentionally rebuilds its feature cache to measure cost.
                if bool(job.get('fresh_cache',False)):
                    continue
                spec=_feature_spec(job,dataset,seed,root,sweep)
                key=('kernel',dataset,spec.cache_key())
                if key in seen: continue
                seen.add(key)
                rows.append({
                    'kind':'kernel', 'dataset':dataset,
                    'suite_config':row['suite_config'], 'job_index':int(row['job_index']),
                    'seed':seed, 'sweep_json':json.dumps(sweep,sort_keys=True),
                    'cache_key':spec.cache_key(),
                })
            elif job['kind'] in {'gps','graphgps'}:
                if bool(job.get('fresh_posenc',False)):
                    continue
                vals=job.get('grid',{}).get('lap_pe_dim',[0])
                if not isinstance(vals,list): vals=[vals]
                for k in sorted({int(v) for v in vals if int(v)>0}):
                    key=('lappe',dataset,k)
                    if key in seen: continue
                    seen.add(key)
                    rows.append({'kind':'lappe','dataset':dataset,'lap_pe_dim':k})
    out=root/args.out; out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w') as f:
        for r in rows: f.write(json.dumps(r,sort_keys=True)+'\n')
    counts={}
    for r in rows: counts[r['kind']]=counts.get(r['kind'],0)+1
    print(json.dumps({'output':str(out.relative_to(root)),'tasks':len(rows),'by_kind':counts},indent=2))

if __name__=='__main__': main()
