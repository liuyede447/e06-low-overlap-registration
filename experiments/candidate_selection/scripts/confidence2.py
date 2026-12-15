"""Accept/reject by the frozen score with thresholds from the whole development split, by overlap. Rules: results/extend2/plan.md (last section).

Usage: python scripts/confidence2.py
"""
import json

import numpy as np

from confidence import table
from pool_selection import ROOT, RUN, load

DATA = ROOT.parents[1] / "04_data/processed"
BINS = ((0.1, 0.2), (0.2, 0.3), (0.3, 1.01))


def overlap(R, folder):
    out = []
    for r in R:
        with np.load(DATA / folder / f"{r['id']}.npz") as z:
            out.append(float(z["overlap"]))
    return np.array(out)


def threshold(ok, c, alpha):
    """Smallest value whose whole block of ties keeps the accepted error at or below alpha."""
    v = np.unique(c)
    good = [x for x in v if 1 - ok[c >= x].mean() <= alpha]
    return float(min(good)) if good else np.inf


def main():
    D, V = load(RUN), load("v1")
    TD, TV, od, ov = table(D), table(V), overlap(D, "dev_fpfh"), overlap(V, "holdout_v1")
    res = {}
    for a in (0.05, 0.10):
        th = threshold(TD[:, 0], TD[:, 2], a)
        res[f"alpha {a}"] = {}
        for name, T, o in (("dev", TD, od), ("V1", TV, ov)):
            acc, row = T[:, 2] >= th, {}
            for lo, hi in ((0, 9),) + BINS:
                m = (o > lo) & (o <= hi)
                k = m & acc
                row["all" if hi == 9 else f"{lo}-{min(hi, 1)}"] = {"pairs": int(m.sum()), "accepted_pct": round(100 * float(acc[m].mean()), 1), "error_pct": round(100 * float(1 - T[k, 0].mean()), 2) if k.any() else None, "errors": int((1 - T[k, 0]).sum())}
            res[f"alpha {a}"][name] = row
    (ROOT / "results/confidence/by_overlap.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for a, x in res.items():
        for n, row in x.items():
            for b, v in row.items():
                print(a, n, b, v)


if __name__ == "__main__":
    main()
