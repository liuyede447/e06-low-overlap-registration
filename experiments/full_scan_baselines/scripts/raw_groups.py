"""Where the KITTI difference of comparison A on raw clouds arises: per distance subset and scan group. Description only, after the result."""
import json
from collections import defaultdict

import numpy as np

from inputs import OUT, Group, read

g = Group("kitti")
R = {k: read(OUT / f"svc_raw/kitti/{k}.npz") for k in g.ids()}
items = {k: g.items[k] for k in R}
print("item example", list(items.items())[0])
G = defaultdict(list)
for k, r in R.items():
    G[str(r["cluster"])].append(r)
m = lambda L, q: round(100 * float(np.mean([bool(r[q]) for r in L])), 1)
S = {"all": list(R.values())} | {s: [r for k, r in R.items() if k.startswith(s)] for s in ("lc1", "lc2")} | {f"group {c}": G[c] for c in sorted(G, key=lambda c: -len(G[c]))[:10]}
S |= {"all but 107": [r for r in R.values() if str(r["cluster"]) != "107"], "truth passes": [r for r in R.values() if r["truth_passes"]], "truth fails": [r for r in R.values() if not r["truth_passes"]]}
for c in ("lc1", "lc2"):
    S |= {f"{c} group 107": [r for k, r in R.items() if k.startswith(c) and str(r["cluster"]) == "107"], f"{c} group 0": [r for k, r in R.items() if k.startswith(c) and str(r["cluster"]) == "0"]}
for n, L in S.items():
    print(f"{n:16s} n={len(L):5d} truth passes {m(L,'truth_passes'):5.1f} | E06 {m(L,'e06'):5.1f} | order alone {m(L,'a_first_ok'):5.1f} | +SVC {m(L,'a_ok'):5.1f} | none passed {100*np.mean([int(r['a_rank'])==0 for r in L]):5.1f} | points {np.median([np.mean(r['points']) for r in L]):.0f}")
