#!/usr/bin/env python3
"""Per-dataset tie statistics from the shared feature tensors (written once, so tables do not need the tensors)."""
import json, torch
import revlib as L
out = {}
for ds in L.TU_OTHER + ["REDDIT-BINARY", "ZINC"]:
    p = L.master_path(ds, L.headline_spec(ds, "EPK-GKN").cutoff)
    if not p.exists():
        continue
    m = torch.load(p)
    out[ds] = {"tied_pair_fraction": float(m["tie_pairs"].sum() / m["pairs"].sum()), "graphs_with_tie": float((m["tie_pairs"] > 0).float().mean()),
               "graphs": int(m["rep"].shape[0]), "support_max_length": int(m["cutoff"]), "config_cutoff": int(m.get("config_cutoff", m["cutoff"])),
               "build_wall_seconds": float(m["wall_seconds"]), "sum_seconds_representative": float(m["t_rep"].sum()), "sum_seconds_tie_averaged": float(m["t_tie"].sum())}
    print(ds, out[ds], flush=True)
(L.RECORDS / "tu_tie_feature_stats.json").write_text(json.dumps(out, indent=1))
