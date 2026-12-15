"""Evaluation metrics and paired statistical hypothesis tests (Bootstrap, McNemar, Wilcoxon)."""

from __future__ import annotations
import numpy as np
from scipy import stats


def pose_errors(gt: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    """Compute Rotation Error (deg) and Translation Error (same linear unit as gt)."""
    gt = np.asarray(gt, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    cos = np.clip(0.5 * (np.trace(pred[:3, :3].T @ gt[:3, :3]) - 1.0), -1.0, 1.0)
    re = float(np.degrees(np.arccos(cos)))
    te = float(np.linalg.norm(gt[:3, 3] - pred[:3, 3]))
    return re, te


def is_success(re: float, te: float, re_thresh: float = 15.0, te_thresh: float = 0.30) -> bool:
    """Strict inequality matching upstream TurboReg exp_3dmatch.py."""
    return bool((re < re_thresh) and (te < te_thresh))


def paired_bootstrap_ci(
    base_ok: np.ndarray,
    cand_ok: np.ndarray,
    n_boot: int = 10000,
    seed: int = 2026,
    alpha: float = 0.05,
) -> dict:
    """Paired bootstrap confidence interval on Registration Recall difference (in percentage points).

    base_ok: (N,) boolean or [0,1] float array
    cand_ok: (N,) or (S, N) array (if multi-seed, averages per-pair success across seeds before resampling)
    """
    b = np.asarray(base_ok, dtype=np.float64)
    c = np.asarray(cand_ok, dtype=np.float64)
    if c.ndim == 2:
        c_pair = c.mean(axis=0)
    else:
        c_pair = c
    if b.shape != c_pair.shape:
        raise ValueError(f"Shape mismatch: {b.shape} vs {c_pair.shape}")

    diff_pp = 100.0 * (c_pair - b)
    n = diff_pp.shape[0]
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    # Chunked resampling to keep peak memory < 20 MB
    chunk = 500
    for s0 in range(0, n_boot, chunk):
        s1 = min(n_boot, s0 + chunk)
        idx = rng.integers(0, n, size=(s1 - s0, n))
        boot_means[s0:s1] = diff_pp[idx].mean(axis=1)

    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "n_pairs": int(n),
        "rr_base_pct": round(float(100.0 * b.mean()), 2),
        "rr_cand_pct": round(float(100.0 * c_pair.mean()), 2),
        "delta_rr_pp": round(float(diff_pp.mean()), 2),
        "ci95_low_pp": round(lo, 2),
        "ci95_high_pp": round(hi, 2),
        "se_pp": round(float(boot_means.std(ddof=1)), 3),
    }


def mcnemar_exact_test(base_ok: np.ndarray, cand_ok: np.ndarray) -> dict:
    """Exact two-sided binomial McNemar test on paired binary outcomes."""
    b = np.asarray(base_ok, dtype=bool)
    c = np.asarray(cand_ok, dtype=bool)
    if b.shape != c.shape:
        raise ValueError("base_ok and cand_ok must have identical 1D shape")
    n01 = int((~b & c).sum())  # baseline failed, candidate succeeded
    n10 = int((b & ~c).sum())  # baseline succeeded, candidate failed
    n11 = int((b & c).sum())
    n00 = int((~b & ~c).sum())
    discordant = n01 + n10
    if discordant == 0:
        pval = 1.0
    else:
        pval = float(stats.binomtest(n01, discordant, p=0.5, alternative="two-sided").pvalue)
    return {
        "n11_both_ok": n11,
        "n00_both_fail": n00,
        "n01_cand_rescued": n01,
        "n10_cand_lost": n10,
        "net_gain_pairs": n01 - n10,
        "discordant_pairs": discordant,
        "p_value": pval,
    }


def shared_error_summary(
    base_ok: np.ndarray,
    base_re: np.ndarray,
    base_te: np.ndarray,
    cand_ok: np.ndarray,
    cand_re: np.ndarray,
    cand_te: np.ndarray,
) -> dict:
    """Compute RE/TE both on each method's own successes and on shared successes (avoiding survivorship bias)."""
    b_ok = np.asarray(base_ok, dtype=bool)
    c_ok = np.asarray(cand_ok, dtype=bool)
    shared = b_ok & c_ok

    res = {
        "base_own_mean_re": round(float(np.mean(base_re[b_ok])), 3) if b_ok.any() else None,
        "base_own_mean_te": round(float(np.mean(base_te[b_ok])), 4) if b_ok.any() else None,
        "cand_own_mean_re": round(float(np.mean(cand_re[c_ok])), 3) if c_ok.any() else None,
        "cand_own_mean_te": round(float(np.mean(cand_te[c_ok])), 4) if c_ok.any() else None,
        "n_shared_ok": int(shared.sum()),
    }
    if int(shared.sum()) >= 5:
        res["shared_base_mean_re"] = round(float(np.mean(base_re[shared])), 3)
        res["shared_cand_mean_re"] = round(float(np.mean(cand_re[shared])), 3)
        res["shared_base_mean_te"] = round(float(np.mean(base_te[shared])), 4)
        res["shared_cand_mean_te"] = round(float(np.mean(cand_te[shared])), 4)
    return res
