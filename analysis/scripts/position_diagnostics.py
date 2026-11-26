#!/usr/bin/env python3
"""What the position-removing controls do to the graph vectors, before any training.

    python position_diagnostics.py            (needs the master tensors of the follow-up study in analysis/store)

For each headline dataset and each of: positional lift (full_pos), every channel averaged over positions within a
length (full_meanrep), only the added channels averaged (full_addmean), length sums (full_len), it reports
  * the median over graphs of ||v_arm|| / ||v_full_pos|| before graph normalization;
  * the effective rank exp(H(p)), p = normalized squared singular values, of the centered matrix of normalized
    graph vectors that the template network receives;
  * the share of the positional vector's squared norm that lies in within-length positional variation of the
    raw channels and of the added channels (what each control removes).
Writes analysis/records/position_diagnostics.json.
"""
from __future__ import annotations
import json
import numpy as np, torch
import revlib as L

ARMS = ["full_pos", "full_addmean", "full_meanrep", "full_len"]


def eff_rank(x: torch.Tensor) -> float:
    x = x.double(); x = x - x.mean(0, keepdim=True)
    s = torch.linalg.svdvals(x); p = (s * s) / (s * s).sum()
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


def main():
    out = {}
    for ds in L.HEADLINE:
        spec = L.headline_spec(ds, "EPK-GKN")
        m = torch.load(L.master_path(ds, spec.cutoff), weights_only=False)
        gids = None
        res = {"graphs": int(m["rep"].shape[0]), "x_dim": int(m["x_dim"]), "arms": {}}
        raw_vec = {}
        for arm in ARMS:
            b, _, _ = L.make_arm(m, arm, "rep", False, gids)
            raw_vec[arm] = torch.cat([b[r] for r in sorted(b)], dim=1).double()
        n0 = torch.linalg.vector_norm(raw_vec["full_pos"], dim=1)
        keep = n0 > 0
        for arm in ARMS:
            v = raw_vec[arm]; nv = torch.linalg.vector_norm(v, dim=1)
            bn, _, _ = L.make_arm(m, arm, "rep", spec.normalize_graph, gids)
            vn = torch.cat([bn[r] for r in sorted(bn)], dim=1)
            res["arms"][arm] = {"dim": int(v.shape[1]), "norm_ratio_median": float((nv[keep] / n0[keep]).median()),
                                "norm_ratio_p05": float(torch.quantile(nv[keep] / n0[keep], 0.05)), "effective_rank": eff_rank(vn)}
        # squared-norm share removed by each control (same tensor shape, so differences are well defined)
        d_add = ((raw_vec["full_pos"] - raw_vec["full_addmean"]) ** 2).sum(1)
        d_all = ((raw_vec["full_pos"] - raw_vec["full_meanrep"]) ** 2).sum(1)
        res["positional_variation_share"] = {"added_channels_median": float((d_add[keep] / n0[keep] ** 2).median()),
                                             "all_channels_median": float((d_all[keep] / n0[keep] ** 2).median())}
        out[ds] = res
        print(ds, json.dumps(res))
    (L.RECORDS / "position_diagnostics.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
