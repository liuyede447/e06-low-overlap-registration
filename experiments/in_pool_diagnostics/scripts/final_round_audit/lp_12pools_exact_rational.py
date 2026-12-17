"""Complete 12-pool LP feasibility (HiGHS 1.8.0) and exact rational polygon-clipping verification.
Reads stored pools via experiments/in_pool_diagnostics/scripts/pools.py and writes
results/final_round_audit/lp_12pools_full_audit.csv.
"""
from __future__ import annotations

import csv
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
from pools import load, z3, z5, w as W_FROZEN  # noqa: E402

EPS = 1e-6
POOLS_12 = [
    ("E06", "v4", "V4, FPFH"),
    ("E06", "kitti", "KITTI 10-30m, FPFH"),
    ("E06", "lock_fpfh", "3DLoMatch, FPFH"),
    ("E06", "lock_fcgf", "3DLoMatch, FCGF"),
    ("E06", "lock_predator", "3DLoMatch, Predator"),
    ("E06", "lock_geotr", "3DLoMatch, GeoTransformer"),
    ("SC2-PCR", "svc_v4", "V4, FPFH"),
    ("SC2-PCR", "svc_kitti", "KITTI 10-30m, FPFH"),
    ("SC2-PCR", "svc_lock_fpfh", "3DLoMatch, FPFH"),
    ("SC2-PCR", "svc_lock_fcgf", "3DLoMatch, FCGF"),
    ("SC2-PCR", "svc_lock_predator", "3DLoMatch, Predator"),
    ("SC2-PCR", "svc_lock_geotr", "3DLoMatch, GeoTransformer"),
]


def clip_polygon(poly, a, b, c):
    """Clip 2D convex polygon in exact rational arithmetic by a*x + b*y + c >= 0."""
    if not poly:
        return []
    out = []
    n = len(poly)
    for i in range(n):
        p1, p2 = poly[i], poly[(i + 1) % n]
        v1 = a * p1[0] + b * p1[1] + c
        v2 = a * p2[0] + b * p2[1] + c
        if v1 >= 0:
            out.append(p1)
        if (v1 >= 0) != (v2 >= 0):
            t = v1 / (v1 - v2)
            out.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
    return out


def exact_rational_class(c_row, W_rows):
    """Exact rational classification on the 2D simplex w=(x, y, 1-x-y) >= 0."""
    poly = [(Fraction(0), Fraction(0)), (Fraction(1), Fraction(0)), (Fraction(0), Fraction(1))]
    cF = [Fraction(float(v)) for v in c_row]
    W_F = [[Fraction(float(v)) for v in row] for row in W_rows]
    # Test weak feasibility (>= 0) first
    p_weak = poly
    for wF in W_F:
        d = [cF[k] - wF[k] for k in range(3)]
        p_weak = clip_polygon(p_weak, d[0] - d[2], d[1] - d[2], d[2])
        if not p_weak:
            return "infeasible"
    # Test strict feasibility: any vertex or centroid of p_weak strictly > 0 for all j
    cx = sum(pt[0] for pt in p_weak) / len(p_weak)
    cy = sum(pt[1] for pt in p_weak) / len(p_weak)
    for pt in p_weak + [(cx, cy)]:
        w3 = (pt[0], pt[1], Fraction(1) - pt[0] - pt[1])
        if all(sum(w3[k] * (cF[k] - wF[k]) for k in range(3)) > 0 for wF in W_F):
            return "feasible"
    return "tie"


def highs_margin(c_row, W_rows):
    d = c_row[None, :] - W_rows
    r = linprog(
        np.array([0.0, 0.0, 0.0, -1.0]),
        A_ub=np.c_[-d, np.ones(len(d))],
        b_ub=np.zeros(len(d)),
        A_eq=[[1.0, 1.0, 1.0, 0.0]],
        b_eq=[1.0],
        bounds=[(0.0, None)] * 3 + [(None, None)],
        method="highs",
    )
    assert r.status == 0, f"HiGHS status {r.status}"
    return float(r.x[-1])


def main():
    out_rows = []
    for gen, key, label in POOLS_12:
        P = load(key)
        N = len(P)
        fail = noc = inp = feas = tie = inf = d5 = d3 = ndt = ndi = ft = disagree = 0
        for r in P:
            ok = r["ok"]
            if ok[r["best"]]:
                continue
            fail += 1
            if not ok.any():
                noc += 1
                continue
            inp += 1
            Z3 = z3(r["b"], r["o"], r["f"])
            Z5 = z5(r["b"], r["o"], r["f"])
            C3, W3 = Z3[ok], Z3[~ok]
            C5, W5 = Z5[ok], Z5[~ok]
            dom5 = bool(((W5[None] >= C5[:, None]).all(2).any(1)).all())
            dom3 = bool(((W3[None] >= C3[:, None]).all(2).any(1)).all())
            best_t = max(highs_margin(c, W3) for c in C3)
            cls_h = "feasible" if best_t > EPS else ("tie" if abs(best_t) <= EPS else "infeasible")
            r_classes = {exact_rational_class(c, W3) for c in C3}
            cls_r = "feasible" if "feasible" in r_classes else ("tie" if "tie" in r_classes else "infeasible")
            if cls_h != cls_r:
                disagree += 1
            if cls_h == "feasible":
                feas += 1
            elif cls_h == "tie":
                tie += 1
            else:
                inf += 1
            if dom5:
                d5 += 1
            elif dom3:
                d3 += 1
            else:
                if cls_h == "tie":
                    ndt += 1
                elif cls_h == "infeasible":
                    ndi += 1
            # Support-floor tie check
            if dom3 and not dom5:
                Zfl = np.c_[np.log(np.maximum(r["b"], 0.3)), r["o"], -r["f"]]
                if ((Zfl[~ok][None] >= Zfl[ok][:, None]).all(2).any(1)).all():
                    ft += 1
        assert disagree == 0 and noc + inp == fail and feas + tie + inf == inp and d5 + d3 + ndt + ndi == tie + inf
        e06_ok = N - fail
        out_rows.append(dict(
            generator=gen, key=key, label=label, n_pairs=N, failures=fail, no_correct=noc, inpool=inp,
            lp_feasible=feas, lp_tie=tie, lp_infeasible=inf, dom5=d5, dom3_only=d3, nondom_tie=ndt,
            nondom_inf=ndi, floor_ties=ft, e06_frozen_cnt=e06_ok, lp_ub_cnt=e06_ok + feas,
            mono5_ceil_cnt=(N - noc) - d5, pool_ceil_cnt=N - noc, rational_disagree=disagree,
        ))
        print(f"{gen:7s} {key:18s} N={N:4d} Fail={fail:4d} NoC={noc:4d} InP={inp:3d} Feas={feas:2d} Tie={tie:2d} Inf={inf:2d} 5D={d5:2d} 3D={d3:2d} ND={ndt}/{ndi} disagree={disagree}")
    out_p = HERE.parents[2] / "results" / "final_round_audit" / "lp_12pools_reverified.csv"
    with open(out_p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"Verified 12/12 pools (0 rational disagreements). Wrote {out_p}")


if __name__ == "__main__":
    main()
