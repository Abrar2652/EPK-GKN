#!/usr/bin/env python3
"""Local multi-GPU orchestrator for the experiment manifests on a node without Slurm.

Replaces the Slurm array jobs with a fixed pool of worker slots, each pinned to one GPU via
``CUDA_VISIBLE_DEVICES``.  Semantics mirror ``slurm/array_job.sbatch`` + ``scripts/run_task.py``:

* suites run in a priority order so the critical evidence lands first;
* tasks whose result JSON already has ``status == "ok"`` are skipped;
* result JSONs with ``status == "error"`` are removed and rerun (restart-safe);
* the ``efficiency`` suite runs in isolation (one worker, nothing else on the node) so its
  timing / memory numbers are not polluted by concurrent tasks;
* finally ``aggregate.py`` and ``plot_results.py`` are executed.
"""
from __future__ import annotations
import argparse, json, os, queue, signal, subprocess, sys, threading, time
from pathlib import Path

DEFAULT_ORDER = ['tu_main', 'modern_main', 'placement', 'feature_degradation', 'convergence',
                 'ablations', 'perturbation', 'efficiency']


def result_path(root: Path, suite: str, index: int, row: dict) -> Path:
    key = f"{index:06d}_{row['dataset']}_j{row['job_index']}_f{row['fold']}_s{row['seed']}"
    return root / 'results' / suite / f'{key}.json'


def result_status(p: Path):
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text()).get('status')
    except Exception:
        return 'corrupt'


def collect(root: Path, suites, retry_failed: bool):
    tasks = []
    stats = {}
    for suite in suites:
        m = root / 'manifests' / f'{suite}.jsonl'
        if not m.exists():
            continue
        rows = [json.loads(l) for l in m.read_text().splitlines() if l.strip()]
        ok = skipped_err = 0
        for i, row in enumerate(rows):
            p = result_path(root, suite, i, row)
            st = result_status(p)
            if st == 'ok':
                ok += 1; continue
            if st is not None:
                if retry_failed:
                    p.unlink()
                else:
                    skipped_err += 1; continue
            tasks.append((suite, m, i, row))
        stats[suite] = {'total': len(rows), 'done': ok, 'queued': len(rows) - ok - skipped_err, 'kept_failed': skipped_err}
    return tasks, stats


class Pool:
    def __init__(self, root: Path, py: str, gpus, workers_per_gpu: int, omp: int, logdir: Path):
        self.root, self.py, self.gpus, self.wpg, self.omp, self.logdir = root, py, gpus, workers_per_gpu, omp, logdir
        self.q = queue.Queue(); self.lock = threading.Lock(); self.children = {}
        self.done = 0; self.failed = []; self.total = 0; self.stop = False; self.t0 = time.time()

    def worker(self, gpu: str):
        env = dict(os.environ)
        env.update({'CUDA_VISIBLE_DEVICES': gpu, 'PYTHONPATH': f"{self.root/'src'}:{env.get('PYTHONPATH','')}",
                    'OMP_NUM_THREADS': str(self.omp), 'MKL_NUM_THREADS': str(self.omp), 'OPENBLAS_NUM_THREADS': str(self.omp)})
        while not self.stop:
            try:
                suite, manifest, i, row = self.q.get_nowait()
            except queue.Empty:
                return
            log = self.logdir / f'{suite}_{i:06d}.log'
            t = time.time()
            with log.open('w') as fh:
                proc = subprocess.Popen([self.py, str(self.root/'scripts'/'run_task.py'), '--root', str(self.root),
                                         '--manifest', str(manifest), '--index', str(i), '--device', 'auto'],
                                        stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(self.root))
                with self.lock: self.children[proc.pid] = proc
                rc = proc.wait()
                with self.lock: self.children.pop(proc.pid, None)
            with self.lock:
                self.done += 1
                if rc != 0: self.failed.append((suite, i))
                el = (time.time() - self.t0) / 3600
                print(f"[local-gpu{gpu}] {self.done}/{self.total} {suite} idx={i} {row['dataset']} j{row['job_index']} f{row['fold']} s{row['seed']} "
                      f"{'OK' if rc==0 else f'FAIL(rc={rc})'} {(time.time()-t)/60:.1f}min (elapsed {el:.2f}h)", flush=True)
                self.write_progress()

    def write_progress(self):
        (self.root / 'logs' / 'local_progress.json').write_text(json.dumps({
            'done': self.done, 'total': self.total, 'failed': self.failed, 'elapsed_hours': (time.time()-self.t0)/3600,
            'updated': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=2))

    def run(self, tasks, workers_per_gpu=None):
        for t in tasks: self.q.put(t)
        self.total = len(tasks); self.done = 0; self.t0 = time.time()
        wpg = self.wpg if workers_per_gpu is None else workers_per_gpu
        threads = [threading.Thread(target=self.worker, args=(g,), daemon=True) for g in self.gpus for _ in range(wpg)]
        for th in threads: th.start()
        for th in threads: th.join()

    def terminate(self):
        self.stop = True
        with self.lock:
            for p in list(self.children.values()):
                try: p.terminate()
                except Exception: pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    ap.add_argument('--gpus', default='0,1')
    ap.add_argument('--workers-per-gpu', type=int, default=4)
    ap.add_argument('--omp-threads', type=int, default=2)
    ap.add_argument('--efficiency-omp-threads', type=int, default=4, help='matches SBATCH_CPUS default used by the Slurm path')
    ap.add_argument('--suites', default=','.join(DEFAULT_ORDER))
    ap.add_argument('--no-isolate-efficiency', action='store_true')
    ap.add_argument('--no-retry-failed', action='store_true')
    ap.add_argument('--no-aggregate', action='store_true')
    ap.add_argument('--max-tasks', type=int, default=0, help='debug: run at most this many tasks')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    root = Path(args.root).resolve(); py = sys.executable
    gpus = [g.strip() for g in args.gpus.split(',') if g.strip()]
    suites = [s.strip() for s in args.suites.split(',') if s.strip()]
    logdir = root / 'logs' / 'tasks'; logdir.mkdir(parents=True, exist_ok=True)

    tasks, stats = collect(root, suites, retry_failed=not args.no_retry_failed)
    print('[local] suite status:', json.dumps(stats), flush=True)
    if args.max_tasks: tasks = tasks[:args.max_tasks]
    if args.dry_run:
        print(f'[local] would run {len(tasks)} tasks on gpus={gpus} x {args.workers_per_gpu}'); return

    isolate = not args.no_isolate_efficiency
    main_tasks = [t for t in tasks if not (isolate and t[0] == 'efficiency')]
    eff_tasks = [t for t in tasks if isolate and t[0] == 'efficiency']

    pool = Pool(root, py, gpus, args.workers_per_gpu, args.omp_threads, logdir)
    def _sig(signum, frame):
        print(f'[local] signal {signum}: terminating children', flush=True); pool.terminate(); sys.exit(130)
    signal.signal(signal.SIGTERM, _sig); signal.signal(signal.SIGINT, _sig)

    if main_tasks:
        print(f'[local] phase 1: {len(main_tasks)} tasks on gpus={gpus} x {args.workers_per_gpu} workers', flush=True)
        pool.run(main_tasks)
        failed_main = list(pool.failed)
    else:
        failed_main = []
    failed_eff = []
    if eff_tasks:
        print(f'[local] phase 2 (isolated efficiency): {len(eff_tasks)} tasks, 1 worker on gpu {gpus[0]}', flush=True)
        eff_pool = Pool(root, py, gpus[:1], 1, args.efficiency_omp_threads, logdir)
        eff_pool.run(eff_tasks, workers_per_gpu=1)
        failed_eff = list(eff_pool.failed)
    print(f'[local] training finished. failed tasks: {len(failed_main)+len(failed_eff)} {failed_main+failed_eff}', flush=True)
    if not args.no_aggregate:
        env = dict(os.environ); env['PYTHONPATH'] = f"{root/'src'}:{env.get('PYTHONPATH','')}"
        subprocess.call([py, str(root/'scripts'/'aggregate.py'), '--root', str(root)], env=env, cwd=str(root))
        subprocess.call([py, str(root/'scripts'/'plot_results.py'), '--root', str(root)], env=env, cwd=str(root))
    sys.exit(1 if (failed_main or failed_eff) else 0)


if __name__ == '__main__':
    main()
