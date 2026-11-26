import sys, time, torch
from revlib import build_master, headline_spec
for ds in sys.argv[1:]:
    cutoff = headline_spec(ds, "EPK-GKN").cutoff
    t0 = time.time(); p = build_master(ds, cutoff, workers=34)
    print(ds, cutoff, tuple(p["rep"].shape), f"wall {time.time()-t0:.1f}s", "tie pair fraction", float(p["tie_pairs"].sum()) / float(p["pairs"].sum()),
          "graphs with any tie", float((p["tie_pairs"] > 0).float().mean()), "sum t_rep", float(p["t_rep"].sum()), "sum t_tie", float(p["t_tie"].sum()), flush=True)
