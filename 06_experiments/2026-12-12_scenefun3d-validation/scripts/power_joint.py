"""Joint pass probability of the V4 verdicts A1 and A2, before any method runs on V4.

Reads only stored V2 pair results. Never reads V4 fragments or matches.
Each simulated V4 has the 42 qualified scenes with their actual numbers of drawn low- and high-overlap pairs
(results/scenes/*.json, counts only). Every simulated scene takes a random V2 space and draws that many pairs from it
with replacement, so within-scene correlation and the discordance pattern of V2 are kept.

A1 (low): method minus each row >= 2.0 points and the 2.5% scene-bootstrap quantile > 0.
A2 (high): for each row, the 2.5% quantile of method minus row > -1.0 point; a resample without high pairs is dropped.
Rows: TurboReg IN/MAE/MSE, SC2-PCR, HyperGCT, line_fine; raw and refined = 12. "public" = the first 10.

python -I scripts/power_joint.py   -> results/power_joint.json
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import json
from pathlib import Path

import sys

import numpy as np

H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H.parent / "2026-12-10_candidate-funnel/scripts"))
from make_split import space  # noqa: E402  V2 spaces as in the V3 power check
ACC = H.parent / "2026-12-11_registration-accept/results"
ROWS = [f"{m}_{v}" for v in ("raw", "refined") for m in ("turbo_IN", "turbo_MAE", "turbo_MSE", "sc2", "hypergct", "line_fine")]
PUBLIC = [i for i, r in enumerate(ROWS) if not r.startswith("line_fine")]
LINE = [i for i, r in enumerate(ROWS) if r.startswith("line_fine")]
SIMS, BOOT, SEED = 1000, 2000, 20261212


def load():
    S = {"lo": {}, "hi": {}}
    for f in sorted((ACC / "v2/pairs").glob("*.npz")):
        with np.load(f) as z:
            d = float(z["ok"]) - np.concatenate([z["native_raw"], z["native_refined"]]).astype(float)
            S[str(z["dataset"])].setdefault(space(str(z["scene"])), []).append(np.r_[d, float(z["ok"])])
    if not S["lo"] or S["lo"].keys() != S["hi"].keys():
        raise ValueError("Need paired V2 spaces")
    return {k: [np.array(g[name]) for name in sorted(g)] for k, g in S.items()}


def counts():
    lo, hi = [], []
    for f in sorted((H / "results/scenes").glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if r["qualifies"]:
            lo.append(sum(0.1 < p["overlap"] <= 0.3 for p in r["pairs"]))
            hi.append(sum(p["overlap"] > 0.3 for p in r["pairs"]))
    return np.array(lo), np.array(hi)


def simulate(S_lo, S_hi, m_lo, m_hi, target=None):
    # Common random numbers across scenarios, fresh bootstrap within each trial.
    rng = np.random.default_rng(SEED)
    n = len(m_lo)
    delta = np.zeros(2)
    prob = np.zeros(2)
    if target is not None:
        delta = target / 100 - np.mean([a[:, LINE].mean(0) for a in S_lo], axis=0)
        success = np.mean([(a[:, -1:] - a[:, LINE]).mean(0) for a in S_lo], axis=0)
        prob = np.abs(delta) / np.where(delta > 0, success, 1 - success)
        if not np.all((prob >= 0) & (prob <= 1)):
            raise ValueError("Unattainable line_fine target")
    observed = np.zeros(2)
    res = {"A1_all": 0, "A1_public": 0, "A1_line": 0, "A2_all": 0, "A2_public": 0, "A2_line": 0, "A1A2_all": 0, "A1A2_public": 0, "dropped_high_resamples": 0}
    for _ in range(SIMS):
        idx = rng.integers(0, n, (BOOT, n))
        weights = np.zeros((BOOT, n))
        np.add.at(weights, (np.arange(BOOT)[:, None], idx), 1)
        lo_sum, hi_sum = np.zeros((n, len(ROWS))), np.zeros((n, len(ROWS)))
        for j, i in enumerate(rng.integers(len(S_lo), size=n)):
            a, b = S_lo[i], S_hi[i]
            pairs = a[rng.integers(len(a), size=m_lo[j])]
            # Hold method fixed. Flip eligible comparator bits using one uniform
            # per pair for both variants, preserving shared changes where possible.
            u = rng.random((len(pairs), 1))
            if target is not None:
                bits = pairs[:, -1:] - pairs[:, LINE]
                flip = (bits == (delta > 0)) & (u < prob)
                pairs[:, LINE] += flip * np.sign(delta)
            lo_sum[j] = pairs[:, :-1].sum(0)
            if m_hi[j]:
                hi_sum[j] = b[rng.integers(len(b), size=m_hi[j]), :-1].sum(0)
        point = lo_sum.sum(0) / m_lo.sum()
        observed += point[LINE]
        b_lo = (weights @ lo_sum) / (weights @ m_lo)[:, None]
        q_lo = np.quantile(b_lo, 0.025, axis=0)
        a1 = (point >= 0.02) & (q_lo > 0)
        mh = weights @ m_hi
        keep = mh > 0
        res["dropped_high_resamples"] += int((~keep).sum())
        b_hi = (weights @ hi_sum)[keep] / mh[keep][:, None]
        q_hi = np.quantile(b_hi, 0.025, axis=0)
        a2 = q_hi > -0.01
        for tag, ix in (("all", slice(None)), ("public", PUBLIC), ("line", LINE)):
            res[f"A1_{tag}"] += bool(a1[ix].all())
            res[f"A2_{tag}"] += bool(a2[ix].all())
        res["A1A2_all"] += bool(a1.all() and a2.all())
        res["A1A2_public"] += bool(a1[PUBLIC].all() and a2[PUBLIC].all())
    rates = {k: (v / SIMS if not k.startswith("dropped") else v) for k, v in res.items()}
    rates["line_low_realized_points_raw_refined"] = (100 * observed / SIMS).round(4).tolist()
    return rates


def neff(m, rho):
    m = m.astype(float)
    return m.sum() ** 2 / ((1 - rho) * m.sum() + rho * (m ** 2).sum())


def main():
    m_lo, m_hi = counts()
    out = {"scenes": len(m_lo), "low_pairs": int(m_lo.sum()), "high_pairs": int(m_hi.sum()), "scenes_without_high": int((m_hi == 0).sum()),
           "sims": SIMS, "boot": BOOT, "seed": SEED, "rows": ROWS}
    v2 = load()
    out["V2_mean_difference_points"] = {g: dict(zip(ROWS, np.round(100 * np.concatenate(v2[g])[:, :-1].mean(0), 2).tolist())) for g in ("lo", "hi")}
    out["V2_spaces"] = {g: len(v2[g]) for g in ("lo", "hi")}
    for rho in (0.05, 0.108, 0.2):
        out.setdefault("N_eff", {})[str(rho)] = {"low": round(neff(m_lo, rho), 1), "high": round(neff(m_hi[m_hi > 0], rho), 1)}
    out["V2_space_equal_points"] = {g: dict(zip(ROWS, (100 * np.mean(
        [a[:, :-1].mean(0) for a in v2[g]], axis=0)).round(5).tolist())) for g in v2}
    out["design"] = ("V2 only. One uniform space per scene shared across strata. "
                     "Shared pair uniforms flip eligible line_fine bits to target equal-space means. "
                     "Common draws across scenarios. A2 conditional on historical high overlap.")
    out["as_V2"] = simulate(v2["lo"], v2["hi"], m_lo, m_hi)
    for target in (3.0, 4.69, 6.0):
        out[f"line_fine_low_true_{target}"] = simulate(v2["lo"], v2["hi"], m_lo, m_hi, target)
    (H / "results/power_joint.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows",)}, indent=1))


if __name__ == "__main__":
    main()
