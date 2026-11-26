#!/usr/bin/env python3
"""Local (no-Slurm) parallel runner for the shared CPU precompute manifest.

Mirrors ``slurm/precompute_array.sbatch`` on a single multi-core node: every manifest row is
executed through ``scripts/precompute_task.py`` in its own process.  Rows whose cache file
already exists are skipped, the most expensive datasets are scheduled first so the tail is
short, and the run is restart-safe.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# Rough relative preprocessing cost per dataset (bigger first).  Only affects scheduling order.
COST_RANK = {
    'REDDIT-MULTI-5K': 100, 'DD': 90, 'REDDIT-BINARY': 80, 'COLLAB': 70, 'ogbg-molhiv': 60, 'NCI1': 50,
    'PROTEINS': 40, 'ZINC': 35, 'ENZYMES': 20, 'IMDB-BINARY': 15, 'IMDB-MULTI': 15,
    'BZR': 10, 'PTC_MR': 10, 'MUTAG': 5,
}


def cache_path(root: Path, row: dict) -> Path:
    if row['kind'] == 'kernel':
        return root / 'cache' / 'features' / row['dataset'] / f"features_{row['cache_key']}.pt"
    if row['kind'] == 'lappe':
        return root / 'cache' / 'posenc' / f"{row['dataset'].replace('/', '_')}_lap{row['lap_pe_dim']}.pt"
    raise ValueError(row['kind'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    ap.add_argument('--manifest', default='manifests/precompute/features.jsonl')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 4))
    ap.add_argument('--omp-threads', type=int, default=1)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    root = Path(args.root).resolve(); py = sys.executable
    manifest = root / args.manifest
    rows = [json.loads(l) for l in manifest.read_text().splitlines() if l.strip()]
    todo = [(i, r) for i, r in enumerate(rows) if not cache_path(root, r).exists()]
    todo.sort(key=lambda ir: -COST_RANK.get(ir[1]['dataset'], 30))
    print(f'[precompute-local] manifest rows={len(rows)} cached={len(rows)-len(todo)} todo={len(todo)} workers={args.workers}', flush=True)
    if args.dry_run:
        for i, r in todo: print(i, r['kind'], r['dataset'], r.get('cache_key', r.get('lap_pe_dim')))
        return
    logdir = root / 'logs' / 'precompute'; logdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update({'PYTHONPATH': f"{root/'src'}:{env.get('PYTHONPATH','')}", 'OMP_NUM_THREADS': str(args.omp_threads),
                'MKL_NUM_THREADS': str(args.omp_threads), 'OPENBLAS_NUM_THREADS': str(args.omp_threads)})

    def run(item):
        i, r = item
        log = logdir / f"{i:04d}_{r['dataset']}_{r['kind']}.log"
        t0 = time.time()
        with log.open('w') as fh:
            rc = subprocess.run([py, str(root/'scripts'/'precompute_task.py'), '--root', str(root), '--manifest', str(manifest), '--index', str(i)],
                                stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(root)).returncode
        return i, r, rc, time.time() - t0

    failed = []; done = 0; t_start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run, it) for it in todo]
        for f in as_completed(futs):
            i, r, rc, dt = f.result(); done += 1
            status = 'OK' if rc == 0 else f'FAIL(rc={rc})'
            if rc != 0: failed.append(i)
            print(f"[precompute-local] {done}/{len(todo)} idx={i} {r['kind']} {r['dataset']} {status} {dt/60:.1f}min (elapsed {(time.time()-t_start)/60:.1f}min)", flush=True)
    print(f'[precompute-local] finished: ok={len(todo)-len(failed)} failed={len(failed)} {failed}', flush=True)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
