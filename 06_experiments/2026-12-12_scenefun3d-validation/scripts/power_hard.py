"""Power of the key secondary test "E06 full score vs same-pool SVC-style hard threshold" on V4 low overlap (721 pairs).

Reads only stored per-pair labels of the development set, V1 and V2 (full and hard on the same pool) and the number of
low-overlap pairs per qualified V4 scene (results/scenes/*.json, counts only). No V4 fragment, match or method result.

Test (protocol 11.9): difference of low-overlap success rates (full minus hard), exact McNemar on the discordant pairs
and a 95% scene-cluster bootstrap interval; the verdict line is a lower bound > 0. Each simulated V4 has the 42
qualified scenes with their low-overlap pair counts; every scene takes a random historical space of one source and
draws that many pairs from it with replacement, which keeps the discordance pattern and the between-space spread.
Weak-evidence stratum: 20 <= k < 70 true inlier matches (k from the reference pose, analysis only, not an input).

python -I scripts/power_hard.py   -> results/power_hard.json
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

H = Path(__file__).resolve().parents[1]
E = H.parent
SIMS, BOOT, SEED = 1000, 2000, 20261213
WEAK = (20, 70)


def history():
    """{source: {space: array of (full_ok, hard_ok, k)}} for dev (hard fitted in sample), V1 and V2."""
    S = {"dev": {}, "V1": {}, "V2": {}}
    flips = {r["id"]: r["winner"] for r in csv.DictReader(open(E / "2026-12-13_positive-evidence/results/p01_flip_pairs.csv", encoding="utf-8"))
             if r["set"] == "dev_insample"}
    dev = [r for r in csv.DictReader(open(E / "2026-12-12_evidence-ablation/results/pairs_1306.csv", encoding="utf-8")) if r["set"] == "dev"]
    for r in dev:
        f = r["full"] == "True"
        h = (not f) if r["id"] in flips else f
        if r["id"] in flips and (flips[r["id"]] == "full") != f:
            raise ValueError(f"flip table disagrees with pair table: {r['id']}")
        S["dev"].setdefault(r["space"], []).append((f, h, int(r["inliers"])))
    if sum(len(v) for v in S["dev"].values()) != 653 or len(flips) != 29:
        raise ValueError("dev counts")
    for r in csv.DictReader(open(E / "2026-12-13_positive-evidence/results/p02_pairs.csv", encoding="utf-8")):
        S[r["set"]].setdefault(r["space"], []).append((r["full"] == "True", r["hard"] == "True", int(r["k"])))
    S = {s: {sp: np.array(v, float) for sp, v in g.items()} for s, g in S.items()}
    S["pooled"] = {f"{s}:{sp}": a for s in ("dev", "V1", "V2") for sp, a in S[s].items()}
    return S


def counts():
    lo = []
    for f in sorted((H / "results/scenes").glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if r["qualifies"]:
            lo.append(sum(0.1 < p["overlap"] <= 0.3 for p in r["pairs"]))
    m = np.array(lo)
    if len(m) != 42 or m.sum() != 721:
        raise ValueError(f"expected 42 scenes and 721 low pairs, got {len(m)} and {m.sum()}")
    return m


def observed(spaces):
    a = np.concatenate(list(spaces.values()))
    d = a[:, 0] - a[:, 1]
    w = (a[:, 2] >= WEAK[0]) & (a[:, 2] < WEAK[1])
    return {"pairs": len(a), "full_only": int((d > 0).sum()), "hard_only": int((d < 0).sum()),
            "discordant_share": round(float((d != 0).mean()), 4), "delta_points": round(100 * float(d.mean()), 2),
            "weak_pairs": int(w.sum()), "weak_full_only": int((d[w] > 0).sum()), "weak_hard_only": int((d[w] < 0).sum())}


def simulate(spaces, m, weak_only=False):
    rng = np.random.default_rng(SEED)
    keys = sorted(spaces)
    n = len(m)
    out = {"ci_lower_gt_0": 0, "mcnemar_p_lt_0.05": 0, "both": 0, "empty": 0}
    deltas, pairs_used = [], []
    for _ in range(SIMS):
        idx = rng.integers(0, n, (BOOT, n))
        weights = np.zeros((BOOT, n))
        np.add.at(weights, (np.arange(BOOT)[:, None], idx), 1)
        dsum, cnt, plus, minus = np.zeros(n), np.zeros(n), 0, 0
        for j, i in enumerate(rng.integers(len(keys), size=n)):
            a = spaces[keys[i]]
            p = a[rng.integers(len(a), size=m[j])]
            if weak_only:
                p = p[(p[:, 2] >= WEAK[0]) & (p[:, 2] < WEAK[1])]
            d = p[:, 0] - p[:, 1]
            dsum[j], cnt[j] = d.sum(), len(d)
            plus, minus = plus + int((d > 0).sum()), minus + int((d < 0).sum())
        if cnt.sum() == 0:
            out["empty"] += 1
            continue
        deltas.append(dsum.sum() / cnt.sum())
        pairs_used.append(cnt.sum())
        den = weights @ cnt
        ok = den > 0
        lb = np.quantile((weights @ dsum)[ok] / den[ok], 0.025)
        p_exact = binomtest(plus, plus + minus, 0.5).pvalue if plus + minus else 1.0
        a, b = bool(lb > 0), bool(p_exact < 0.05 and plus > minus)
        out["ci_lower_gt_0"] += a
        out["mcnemar_p_lt_0.05"] += b
        out["both"] += a and b
    res = {k: (v / SIMS if k != "empty" else v) for k, v in out.items()}
    res["mean_delta_points"] = round(100 * float(np.mean(deltas)), 2)
    res["mean_pairs"] = round(float(np.mean(pairs_used)), 1)
    res["mc_se_max"] = round(float(np.sqrt(0.25 / SIMS)), 4)
    return res


def main():
    S, m = history(), counts()
    res = {"what": "power of full minus same-pool SVC-style hard threshold, V4 low overlap, verdict line: scene-cluster 95% lower bound > 0",
           "v4_low_pairs": int(m.sum()), "v4_scenes": len(m), "sims": SIMS, "boot": BOOT, "seed": SEED,
           "weak_stratum_k": list(WEAK), "sources": {}}
    for s in ("dev", "V1", "V2", "pooled"):
        res["sources"][s] = {"history": observed(S[s]), "all_low": simulate(S[s], m), "weak_stratum": simulate(S[s], m, True)}
        print(s, json.dumps(res["sources"][s], ensure_ascii=False))
    (H / "results/power_hard.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
