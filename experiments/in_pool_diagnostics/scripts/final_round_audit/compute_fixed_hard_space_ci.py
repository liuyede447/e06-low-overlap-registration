"""Recompute unified physical-space / group cluster-bootstrap 95% CIs for
Frozen E06 minus Fixed Hard (theta = 0.02, frozen support/overlap weights)
across all 17 pools, matching Table S29(a)'s clustering units and 10,000-draw
seed 20261216 bootstrap protocol.

Usage (from repository root, with candidate pool npz caches available):
    python experiments/in_pool_diagnostics/scripts/final_round_audit/compute_fixed_hard_space_ci.py
    python experiments/in_pool_diagnostics/scripts/final_round_audit/compute_fixed_hard_space_ci.py --check-archived
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve()
RES_DIR = HERE.parents[2] / "results" / "final_round_audit"
sys.path.insert(0, str(HERE.parents[1]))
from pools import load, w, z3  # noqa: E402

MULTI_SCENE_SPACE_POOLS = {"dev", "v1", "v2", "dev_sc2", "dev_ransac", "v1_sc2", "v1_ransac"}


def pair_diff_fixed_hard(r) -> int:
    z = z3(r["b"], r["o"], r["f"])
    idx = np.flatnonzero(r["f"].sum(1) <= 0.02)
    if not len(idx):
        idx = np.arange(len(z))
    pick = idx[(z[idx, :2] @ w[:2]).argmax()]
    return int(r["ok"][r["best"]]) - int(r["ok"][pick])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-archived", action="store_true",
                    help="Verify recomputed rows match archived fixed_hard_space_ci_17pools.csv without overwriting.")
    args = ap.parse_args()

    oof = {
        (r["pool"], r["pair_id"]): r
        for r in csv.DictReader(open(RES_DIR / "logo_oof_predictions.csv", encoding="utf-8-sig"))
    }
    old = {
        r["set"]: r
        for r in csv.DictReader(open(RES_DIR / "06_hard_threshold.csv", encoding="utf-8-sig"))
    }

    rows_out = []
    strict_pos_10k = 0
    strict_pos_100k = 0
    for pn, old_row in old.items():
        pool_rows = load(pn)
        diff = np.array([pair_diff_fixed_hard(r) for r in pool_rows], dtype=float)
        pp = diff.mean() * 100.0
        assert round(pp, 2) == float(old_row["diff02_same"]), f"Delta mismatch on {pn}"

        unit = "physical_space_id" if pn in MULTI_SCENE_SPACE_POOLS else "orig_boot_group"
        groups = [oof[(pn, r["id"])][unit] for r in pool_rows]
        u, inv = np.unique(groups, return_inverse=True)
        a = np.bincount(inv, diff)
        m = np.bincount(inv)
        k = len(u)

        j10 = np.random.default_rng(20261216).integers(0, k, (10000, k))
        lo10, hi10 = np.percentile(a[j10].sum(1) / m[j10].sum(1) * 100.0, [2.5, 97.5])

        j100 = np.random.default_rng(20261216).integers(0, k, (100000, k))
        lo100, hi100 = np.percentile(a[j100].sum(1) / m[j100].sum(1) * 100.0, [2.5, 97.5])

        if lo10 > 0.0:
            strict_pos_10k += 1
        if lo100 > 0.0:
            strict_pos_100k += 1

        rows_out.append({
            "pool": pn,
            "n": str(len(pool_rows)),
            "hard02_cnt": str(int(old_row["hard02_same_weights"])),
            "hard02_rr": str(round(100.0 * int(old_row["hard02_same_weights"]) / len(pool_rows), 2)),
            "diff02_pp": str(round(pp, 2)),
            "boot_clusters": str(k),
            "ci10k_lo": str(round(float(lo10), 2)),
            "ci10k_hi": str(round(float(hi10), 2)),
            "ci100k_lo": str(round(float(lo100), 2)),
            "ci100k_hi": str(round(float(hi100), 2)),
        })

    assert strict_pos_10k == 12 and strict_pos_100k == 12, (strict_pos_10k, strict_pos_100k)
    out_path = RES_DIR / "fixed_hard_space_ci_17pools.csv"
    if args.check_archived:
        archived = list(csv.DictReader(open(out_path, encoding="utf-8")))
        assert archived == rows_out, "Mismatch vs archived fixed_hard_space_ci_17pools.csv"
        print("EXACT MATCH vs archived fixed_hard_space_ci_17pools.csv (17/17 pools, 12/17 > 0)")
    else:
        with open(out_path, "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
            wr.writeheader()
            wr.writerows(rows_out)
        print(f"Wrote {out_path} ({len(rows_out)} pools, strictly > 0: {strict_pos_10k}/17 [10k], {strict_pos_100k}/17 [100k])")


if __name__ == "__main__":
    main()
