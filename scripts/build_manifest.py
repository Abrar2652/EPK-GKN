#!/usr/bin/env python3
from __future__ import annotations
import argparse, itertools, json
from pathlib import Path
import yaml

PROFILES = {
    "reviewer_full": [
        "tu_main", "modern_main", "placement", "feature_degradation",
        "ablations", "convergence", "perturbation", "efficiency",
    ],
    "reviewer_critical": ["tu_main", "modern_main", "placement", "feature_degradation", "convergence", "efficiency"],
    "diagnostics": ["ablations", "perturbation"],
    "core": ["tu_main", "placement", "feature_degradation", "efficiency"],
    "quick": ["placement"],
    "modern_lrgb_optional": ["modern_lrgb_optional"],
}


def sweep_product(sweep):
    if not sweep:
        return [{}]
    keys=list(sweep)
    vals=[v if isinstance(v,list) else [v] for v in (sweep[k] for k in keys)]
    return [dict(zip(keys,c)) for c in itertools.product(*vals)]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--profile", default="reviewer_full", choices=PROFILES)
    ap.add_argument("--out", default="manifests")
    args=ap.parse_args()
    root=Path(args.root).resolve(); out=root/args.out; out.mkdir(parents=True,exist_ok=True)
    # Remove stale manifests so PROFILE selects exactly the requested suites.
    for stale in out.glob("*.jsonl"):
        stale.unlink()
    summary={}
    for suite in PROFILES[args.profile]:
        cfg_path=root/"configs"/"suites"/f"{suite}.yaml"
        cfg=yaml.safe_load(cfg_path.read_text())
        rows=[]
        for ji,job in enumerate(cfg["jobs"]):
            for dataset in cfg["datasets"]:
                for fold in range(int(cfg.get("folds",1))):
                    for seed in cfg.get("seeds",[0]):
                        for sw in sweep_product(job.get("sweep",{})):
                            rows.append({
                                "suite_config": str(cfg_path.relative_to(root)),
                                "job_index": ji, "dataset":dataset, "fold":fold, "seed":seed,
                                "sweep_json":json.dumps(sw,sort_keys=True),
                            })
        mpath=out/f"{suite}.jsonl"
        with mpath.open("w") as f:
            for r in rows: f.write(json.dumps(r)+"\n")
        summary[suite]={"manifest":str(mpath.relative_to(root)),"tasks":len(rows)}
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=="__main__": main()
