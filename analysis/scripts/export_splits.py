#!/usr/bin/env python3
"""Write the split identifiers used by every suite (graph indices in loader order)."""
import json
import revlib as L
from epkgkn.data import TU_DATASETS
out = L.RECORDS / "splits"; out.mkdir(parents=True, exist_ok=True)
for ds in TU_DATASETS + ["ZINC", "ogbg-molhiv"]:
    b = L.load_dataset(ds, L.ROOT / "data")
    seeds = [0, 1, 2] if ds == "REDDIT-BINARY" else [0]
    folds = range(10) if b.fixed_split is None else [0]
    rec = {"dataset": ds, "graphs": len(b.records), "splits": []}
    for f in folds:
        for s in seeds:
            sp = L.get_split(b, fold=f, seed=s)
            e = {"fold": f, "seed": s, "sha": L.split_hash(sp), "sizes": {k: int(len(v)) for k, v in sp.items()}}
            if ds != "ogbg-molhiv":  # the OGB split is distributed with the dataset
                e.update({k: [int(i) for i in v] for k, v in sp.items()})
            rec["splits"].append(e)
    (out / f"{ds}.json").write_text(json.dumps(rec))
    print(ds, len(rec["splits"]), flush=True)
