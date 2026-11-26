#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import yaml


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',default='.'); ap.add_argument('--manifest',default=None); ap.add_argument('--index',type=int,default=None)
    args=ap.parse_args(); root=Path(args.root).resolve(); sys.path.insert(0,str(root/'src'))
    from epkgkn.data import load_dataset, add_cached_laplacian_pe
    from epkgkn.runner import _feature_spec
    from epkgkn.training import get_or_build_features

    manifest=Path(args.manifest or os.environ.get('EPK_PRECOMPUTE_MANIFEST',root/'manifests/precompute/features.jsonl'))
    idx=args.index
    if idx is None: idx=int(os.environ.get('SLURM_ARRAY_TASK_ID','0'))
    lines=manifest.read_text().splitlines(); row=json.loads(lines[idx])
    t0=time.perf_counter(); bundle=load_dataset(row['dataset'],root/'data')
    if row['kind']=='kernel':
        cfg=yaml.safe_load((root/row['suite_config']).read_text())
        job=cfg['jobs'][int(row['job_index'])]
        sweep=json.loads(row.get('sweep_json','{}') or '{}')
        spec=_feature_spec(job,row['dataset'],int(row['seed']),root,sweep)
        feats,seconds,hit=get_or_build_features(bundle,spec,root/'cache/features',False)
        print(json.dumps({'status':'ok','kind':'kernel','dataset':row['dataset'],'cache_key':spec.cache_key(),'graphs':len(feats),'cache_hit':hit,'feature_seconds':seconds,'wall_seconds':time.perf_counter()-t0}))
    elif row['kind']=='lappe':
        seconds,hit,nbytes=add_cached_laplacian_pe(bundle,root/'cache/posenc',int(row['lap_pe_dim']),force_rebuild=False)
        print(json.dumps({'status':'ok','kind':'lappe','dataset':row['dataset'],'lap_pe_dim':row['lap_pe_dim'],'cache_hit':hit,'preprocess_seconds':seconds,'cache_bytes':nbytes,'wall_seconds':time.perf_counter()-t0}))
    else:
        raise ValueError(row['kind'])

if __name__=='__main__': main()
