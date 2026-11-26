#!/usr/bin/env python3
"""Training-only allocation audit (inductive-protocol check), all main-suite datasets.

For every split of the main suites it recomputes, from training graphs only, the path-length
support, the template allocation and realized widths, and (for the one-hot-degree social datasets)
the degree vocabulary, and compares them with the collection-wide values used in the campaign.
Also records which OGB atom-feature branch produced the cached MolHIV vectors.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, torch
import revlib as L
from epkgkn.core import FeatureSpec, allocate_template_channels, load_feature_cache, build_graph_features
from epkgkn.config import load_yaml, resolve_grid
from epkgkn.runner import _feature_spec

TU = ["MUTAG", "PTC_MR", "BZR", "NCI1", "ENZYMES", "PROTEINS", "DD", "IMDB-BINARY", "IMDB-MULTI", "COLLAB", "REDDIT-BINARY", "REDDIT-MULTI-5K"]
out = {}
for suite, datasets, splits in [("tu_main", TU, [(f, 0) for f in range(10)]), ("modern_main", ["ZINC", "ogbg-molhiv"], [(0, 0)])]:
    cfg = load_yaml(L.ROOT / "configs" / "suites" / f"{suite}.yaml")
    job = next(j for j in cfg["jobs"] if j["name"] == "HSP-GKN-reimpl")
    for ds in datasets:
        spec = _feature_spec(job, ds, 0, L.ROOT, {})
        H = int(resolve_grid(job["grid"], ds, L.ROOT)["total_hidden"][0])
        feats = load_feature_cache(L.ROOT / "cache" / "features" / ds / f"features_{spec.cache_key()}.pt")
        R = max(max(f.path_counts) for f in feats)
        pg = np.asarray([[f.path_counts.get(r, 0) for r in range(1, R + 1)] for f in feats], dtype=np.int64)
        bundle = L.load_dataset(ds, L.ROOT / "data")
        coll = L.counts_for(pg, None)
        ch_coll = allocate_template_channels(coll, H)
        ent = {"cutoff": spec.cutoff, "template_budget": H, "graphs": len(feats), "raw_feature_dim": int(feats[0].denr),
               "collection": {"support_max_length": max(r for r, c in coll.items() if c > 0), "realized_width": sum(ch_coll.values())}, "splits": []}
        # per-graph features do not depend on other graphs: rebuild three graphs alone and compare with the cache
        worst = 0.0
        for gi in (0, len(feats) // 2, len(feats) - 1):
            f = build_graph_features(bundle.records[gi], spec)
            worst = max(worst, max(float((f.blocks[r] - feats[gi].blocks[r]).abs().max()) for r in f.blocks))
        ent["standalone_rebuild_max_abs_diff"] = worst
        deg_max = None
        if ds in ("COLLAB", "IMDB-BINARY", "IMDB-MULTI"):
            deg_max = np.asarray([int(torch.bincount(d.edge_index[0], minlength=d.num_nodes).max()) for d in bundle.pyg_data])
            ent["collection"]["degree_vocabulary"] = int(deg_max.max()) + 1
        for fold, seed in splits:
            sp = L.get_split(bundle, fold=fold, seed=seed)
            tr = L.counts_for(pg, sp["train"])
            ch_tr = allocate_template_channels(tr, H)
            held = np.concatenate([sp["val"], sp["test"]])
            sup_tr = max(r for r, c in tr.items() if c > 0)
            unseen = int(sum((pg[i, sup_tr:] > 0).any() for i in held))
            row = {"fold": fold, "train_support_max_length": sup_tr, "support_changed": sup_tr != ent["collection"]["support_max_length"],
                   "allocation_changed": ch_tr != ch_coll, "lengths_with_changed_width": int(sum(ch_tr.get(r, 0) != ch_coll.get(r, 0) for r in set(ch_tr) | set(ch_coll))),
                   "max_abs_width_change": int(max(abs(ch_tr.get(r, 0) - ch_coll.get(r, 0)) for r in set(ch_tr) | set(ch_coll))),
                   "realized_width_train": sum(ch_tr.values()), "heldout_graphs_with_unseen_lengths": unseen}
            if deg_max is not None:
                vt = int(deg_max[sp["train"]].max()) + 1
                row.update({"degree_vocabulary_train": vt, "vocabulary_changed": vt != ent["collection"]["degree_vocabulary"],
                            "heldout_graphs_with_unseen_degree": int((deg_max[held] + 1 > vt).sum())})
            ent["splits"].append(row)
        s = ent["splits"]
        ent["summary"] = {"splits": len(s), "splits_with_changed_allocation": int(sum(r["allocation_changed"] for r in s)),
                          "splits_with_changed_support": int(sum(r["support_changed"] for r in s)),
                          "max_abs_width_change": int(max(r["max_abs_width_change"] for r in s)),
                          "realized_width_train_range": [min(r["realized_width_train"] for r in s), max(r["realized_width_train"] for r in s)],
                          "heldout_graphs_with_unseen_lengths_total": int(sum(r["heldout_graphs_with_unseen_lengths"] for r in s))}
        if deg_max is not None:
            ent["summary"].update({"splits_with_changed_vocabulary": int(sum(r["vocabulary_changed"] for r in s)),
                                   "heldout_graphs_with_unseen_degree_total": int(sum(r["heldout_graphs_with_unseen_degree"] for r in s))})
        if ds == "ogbg-molhiv":
            from ogb.utils.features import get_atom_feature_dims
            dims = get_atom_feature_dims()
            ent["ogb_atom_schema"] = {"field_cardinalities": [int(x) for x in dims], "one_hot_dim": int(sum(dims)),
                                      "cached_raw_feature_dim": int(feats[0].denr), "schema_branch_executed": int(feats[0].denr) == int(sum(dims))}
        out[ds] = ent
        print(ds, json.dumps(ent["summary"]), ent["collection"], "rebuild diff", worst, ent.get("ogb_atom_schema", ""), flush=True)
        del feats
(L.RECORDS / "allocation_audit.json").write_text(json.dumps(out, indent=1))
