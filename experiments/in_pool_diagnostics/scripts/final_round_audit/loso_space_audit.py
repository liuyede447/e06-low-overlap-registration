"""Full runnable grouped out-of-fold calibration audit (Table S29) across all 17 pools.
Computes both:
  (a) Primary grouped out-of-fold calibration: physical-space LOSO on dev/V1/V2 (using
      experiments/candidate_selection/scripts/make_split.py:space()), visit-level LOSO on V4,
      scene-level folds on 3DLoMatch (fragment-group CI), and scan-group folds on KITTI.
  (b) Sensitivity check: original scene-level LOGO on the 7 pools where physical spaces span
      multiple sub-scenes.
Also supports --labelfree-dev for the label-free unit-reference (1, 1, 1) grid sensitivity on
dev, dev_sc2, and dev_ransac, and --verify-only to run fast verification on archived OOF CSVs.

Usage:
  python -B loso_space_audit.py                # full 17-pool recomputation from stored pools
  python -B loso_space_audit.py --pools dev v2 # subset recomputation
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO_EXP = HERE.parents[3]  # experiments/
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(REPO_EXP / "candidate_selection" / "scripts"))

from pools import SETS, load, z3, w as W_FROZEN  # noqa: E402
from make_split import space as make_split_space  # noqa: E402

LIM_ = np.array([.002,.005,.0075,.01,.0125,.015,.0175,.02,.025,.03,.035,.04,.05,.06,.07,.08,.1,.12,.16,.2,.3,9.])
A = np.r_[0, np.round(10**np.linspace(-2, 2, 81), 4), np.inf]
V = np.stack([np.where(np.isinf(A), 0, 1), np.where(np.isinf(A), 1, A)], 1)


def build_soft_simplex() -> np.ndarray:
    """Construct the exact 15,007 normalized non-negative simplex points of run_diag.py."""
    U = np.round(np.arange(-3, 3.0001, 0.05), 2)
    UV = np.stack(np.meshgrid(U, U, indexing="ij"), -1).reshape(-1, 2)
    P = np.c_[np.ones(len(UV)), 10 ** UV]
    P = np.r_[
        P,
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        np.c_[np.ones(len(U)), np.zeros(len(U)), 10 ** U],
        np.c_[np.ones(len(U)), 10 ** U, np.zeros(len(U))],
        np.c_[np.zeros(len(U)), np.ones(len(U)), 10 ** U],
    ]
    P /= P.sum(1, keepdims=True)
    assert len(P) == 15007
    return P


def physical_space(scene: str, split_name: str) -> str:
    if split_name in ("kitti", "v4"):
        return scene
    if scene.startswith("sun3d-brown_bm_"):
        return "sun3d-brown_bm"
    if scene.startswith("sun3d-harvard_c11"):
        return "sun3d-harvard_c11"
    return make_split_space(scene)


def eval_hard_matrix(P_list, w_ref=W_FROZEN) -> np.ndarray:
    H = np.zeros((len(P_list), len(LIM_) * len(V)), bool)
    for i, r in enumerate(P_list):
        Z = z3(r["b"], r["o"], r["f"])[:, :2] * w_ref[:2] @ V.T
        f = r["f"].sum(1)
        ok = r["ok"]
        out = np.zeros((len(LIM_), len(V)), bool)
        for a, t in enumerate(LIM_):
            m = f <= t
            m = m if m.any() else np.ones(len(f), bool)
            g, h = ok & m, ~ok & m
            if g.any():
                out[a] = Z[g].max(0) > (Z[h].max(0) if h.any() else -np.inf)
        H[i] = out.ravel()
    return H


def eval_soft_matrix(P_list, P_grid: np.ndarray, w_ref=W_FROZEN) -> np.ndarray:
    S = np.zeros((len(P_list), len(P_grid)), bool)
    for i, r in enumerate(P_list):
        T = z3(r["b"], r["o"], r["f"]) * w_ref
        ok = r["ok"]
        if ok.any() and not ok.all():
            G = T @ P_grid.T
            S[i] = G[ok].max(0) > G[~ok].max(0)
        else:
            S[i] = bool(ok.any())
    return S


def run_oof(M: np.ndarray, folds: np.ndarray):
    oof = np.zeros(len(folds), bool)
    best_idx = []
    for c in np.unique(folds):
        t = folds == c
        b = int(M[~t].sum(0).argmax())
        oof[t] = M[t, b]
        best_idx.append(b)
    return oof, best_idx


def cluster_ci(diff_vec: np.ndarray, clusters: np.ndarray, seed: int = 20261216, n_boot: int = 10000):
    rng = np.random.default_rng(seed)
    u, inv = np.unique(clusters, return_inverse=True)
    a = np.bincount(inv, diff_vec)
    m = np.bincount(inv)
    j = rng.integers(0, len(u), (n_boot, len(u)))
    lo, hi = np.percentile(a[j].sum(1) / m[j].sum(1) * 100.0, [2.5, 97.5])
    return round(float(lo), 2), round(float(hi), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="*", default=[n for n in SETS if "reseed" not in n])
    ap.add_argument("--labelfree", action="store_true", help="Use label-free unit reference w=(1,1,1)")
    ap.add_argument("--check-archived", action="store_true", help="Assert exact match vs archived logo_pool_stats.csv")
    args = ap.parse_args()

    P_grid = build_soft_simplex()
    w_ref = np.ones(3) if args.labelfree else W_FROZEN
    ref_path = HERE.parents[2] / "results" / "final_round_audit" / "logo_pool_stats.csv"
    ref_map = {r["pool"]: r for r in csv.DictReader(open(ref_path, encoding="utf-8"))} if ref_path.exists() else {}

    for name in args.pools:
        P_list = load(name)
        H = eval_hard_matrix(P_list, w_ref=w_ref)
        S = eval_soft_matrix(P_list, P_grid, w_ref=w_ref)
        orig_group = np.array([r["group"] for r in P_list])
        orig_scene = np.array([r["scene"] for r in P_list])
        sp_fold = orig_group if name == "kitti" else np.array([physical_space(s, name) for s in orig_scene])
        boot_sp = sp_fold if name in ("dev", "v1", "v2", "dev_sc2", "dev_ransac", "v1_sc2", "v1_ransac") else orig_group
        fr = np.array([r["ok"][r["best"]] for r in P_list], dtype=float)

        lh, h_idx = run_oof(H, sp_fold)
        ls, _ = run_oof(S, sp_fold)
        d_sh = round(100.0 * float((ls.astype(float) - lh).mean()), 2)
        ci_sh = cluster_ci(ls.astype(float) - lh, boot_sp)
        d_fh = round(100.0 * float((fr - lh).mean()), 2)
        ci_fh = cluster_ci(fr - lh, boot_sp)
        print(f"{name:14s} N={len(P_list):4d} folds={len(np.unique(sp_fold)):2d} boot={len(np.unique(boot_sp)):3d} "
              f"Hard={100*lh.mean():5.2f} Frozen={100*fr.mean():5.2f} Soft={100*ls.mean():5.2f} "
              f"Soft-Hard={d_sh:+5.2f}[{ci_sh[0]:+.2f},{ci_sh[1]:+.2f}] Frozen-Hard={d_fh:+5.2f}[{ci_fh[0]:+.2f},{ci_fh[1]:+.2f}]")
        if args.check_archived and not args.labelfree and name in ref_map:
            ref = ref_map[name]
            assert int(lh.sum()) == int(ref["hard_loso_space_cnt"]), (name, lh.sum(), ref["hard_loso_space_cnt"])
            assert int(ls.sum()) == int(ref["soft_loso_space_cnt"]), (name, ls.sum(), ref["soft_loso_space_cnt"])
            assert d_sh == float(ref["soft_minus_hard_space"]) and ci_sh == (float(ref["soft_minus_hard_space_lo"]), float(ref["soft_minus_hard_space_hi"]))
            assert d_fh == float(ref["frozen_minus_hard_space"]) and ci_fh == (float(ref["frozen_minus_hard_space_lo"]), float(ref["frozen_minus_hard_space_hi"]))
            print(f"  -> EXACT MATCH with archived logo_pool_stats.csv on {name}")


if __name__ == "__main__":
    main()
