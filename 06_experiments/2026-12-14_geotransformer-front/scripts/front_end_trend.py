"""Descriptive: E06 against the strongest correspondence-based row and the same-pool rows, by matcher, on the same pairs. Reads stored per-pair results only.
Also splits the judged FPFH KITTI result by the sequences HyperGCT was trained on (its misc/split/*_kitti.txt: 00-05 train, 06-07 validation, 08-10 test).
Usage (WSL, plain venv python, cwd = 2026-12-11_registration-accept): python .../front_end_trend.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
RA = HERE.parent / "2026-12-11_registration-accept"
sys.path[:0] = [str(RA / "scripts"), str(HERE / "scripts")]
import gt_report as g  # noqa: E402
import kitti_report as kr  # noqa: E402

TEN = [r for r in g.ROWS if not r.startswith("line")]


def trend(R, hard):
    f = np.array([r["frozen"] for r in R])
    p = np.array([r["pool72"] for r in R])
    best = max(TEN, key=lambda k: np.mean([r[k] for r in R]))
    rows = [best, "support", "regscorer"] + (["hard"] if hard else [])
    b = g.boot(R, rows, low=R[0]["low"])
    return {"pairs": len(R), "e06": round(100 * float(f.mean()), 2), "pool": round(100 * float(p.mean()), 2), "failures": int((~f).sum()), "failures_without_correct_pose_in_pool": int((~f & ~p).sum()), "strongest_of_ten": best} | {("strongest" if k == best else k): b[k] for k in rows}


def main():
    th, wh = g.hard_rule()
    out = {"development": {}, "locked": {}}
    for part, tag in (("development", "used"), ("locked", "locked")):
        for kind in ("fpfh", "fcgf", "predator", "geotr"):
            d = HERE / f"results/{tag}_geotr" if kind == "geotr" else RA / f"results/final/{tag}_{kind}"
            R = [r for r in g.read(d, th, wh, extra=False) if r["low"]]
            assert len(R) == (876 if tag == "used" else 905)
            out[part][kind] = trend(R, hard=part == "development" or kind == "geotr")  # the hard threshold on locked FPFH/FCGF/Predator pools stays uncomputed, as the paper states
    H = HERE.parents[1] / "05_code/third_party/HyperGCT/misc"
    split = {s: [int(x) for x in (H / f"split/{s}_kitti.txt").read_text().split()] for s in ("train", "val", "test")}
    name = {"kitti_lc_test_0_10": "test_0_10", "kitti_lc_test_10_20": "test_10_20", "kitti_lc_test_20_30": "test_20_30"}
    lists = {f: [x.split() for x in (H / f"kitti_lc/{v}.txt").read_text().splitlines()[1:] if x.strip()] for f, v in name.items()}
    seq = {(s, n): int(lists[f][int(n)][0]) for s, f, n, _ in json.loads((RA / "results/kitti/split.json").read_text())["check"]}
    R = []
    for p in sorted((RA / "results/kitti/check").glob("*.npz")):
        with np.load(p) as z:
            R.append({k: z[k] for k in z.files})
    sub, grp, q = np.array([str(r["sub"]) for r in R]), np.array([int(r["group"]) for r in R]), np.array([seq[str(r["sub"]), str(r["num"])] for r in R])
    O, far = kr.outcomes(R, False), np.isin(sub, ["lc1", "lc2"])
    K = {"hypergct_split": split, "pairs_all": {s: int(np.isin(q, v).sum()) for s, v in split.items()}, "pairs_10_30m": {s: int((far & np.isin(q, v)).sum()) for s, v in split.items()}}
    for s, v in split.items():
        m = far & np.isin(q, v)
        K[s] = {"sequences_present": sorted({int(x) for x in q[m]}), "recall": {k: round(100 * float(O[k][m].mean()), 2) for k in ("frozen", "hypergct_refined", "sc2pcr_refined", "hard", "pool72")}, "e06_minus_hypergct_refined": kr.compare(O["frozen"], O["hypergct_refined"], grp, m)}
    out["kitti_fpfh_by_hypergct_split_10_30m"] = K
    (HERE / "results/front_end_trend.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
