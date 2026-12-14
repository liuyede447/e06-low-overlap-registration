"""Same injected pool, two selection rules: support alone versus the full frozen score, for the k* comparison in part C.
Also how often the injected truth itself (not another correct candidate) is the one chosen. Development pairs only.
Usage: python -I scripts/kstar_same_pool.py"""
import csv, json, sys
from pathlib import Path
import numpy as np
import statsmodels.api as sm
H = Path(__file__).resolve().parents[1]; E = H.parent; F = E / "2026-12-10_candidate-funnel"
W0 = json.loads((F / "results/freeze.json").read_text(encoding="utf-8"))["config"]["weights"]; w0 = np.array([W0["lbij"], W0["lov10"], W0["free"]])
rows = {r["id"]: r for r in csv.DictReader(open(H / "results/pairs_k.csv", encoding="utf-8")) if r["set"] == "dev"}
def score(b, e):
    return np.stack([np.log(np.maximum(b, .3)), np.log(e[:, 1] + .02) + np.log(e[:, 6] + .02), e[:, 2] + e[:, 7]], 1) @ w0
out = []
for i, r in rows.items():
    with np.load(F / "results/stages/inject" / f"{i}.npz") as q:
        b, e, ok, ie, iok = q["bij"].astype(float), q["e"].astype(float), q["ok"].copy(), q["inj_e"].astype(float), q["inj_ok"]
    s = int(b.argmin()); b[s], e[s], ok[s] = float(r["truth_support"]), ie[1], iok[1]
    js, jf = int(b.argmax()), int(score(b, e).argmax())
    out.append((int(r["k"]), r["space"], bool(ok[js]), bool(ok[jf]), js == s, jf == s))
k = np.array([o[0] for o in out]); sp = np.array([o[1] for o in out])
def kstar(y):
    def solve(idx):
        f = sm.Logit(y[idx].astype(float), sm.add_constant(np.log1p(k[idx]))).fit(disp=0); a, b = f.params
        return float(np.expm1((np.log(9) - a) / b))
    spaces = np.unique(sp); rng = np.random.default_rng(20261213); bs = []
    for _ in range(2000):
        idx = np.concatenate([np.flatnonzero(sp == spaces[j]) for j in rng.choice(len(spaces), len(spaces))])
        try: bs.append(solve(idx))
        except Exception: pass
    return {"k_star": round(solve(np.arange(len(k))), 1), "space_bootstrap_95": np.round(np.quantile(bs, [.025, .975]), 1).tolist()}
y = {n: np.array([o[c] for o in out]) for c, n in ((2, "support_only_picks_correct"), (3, "full_score_picks_correct"), (4, "support_only_picks_the_injected_truth"), (5, "full_score_picks_the_injected_truth"))}
res = {n: {"rate_%": round(100 * v.mean(), 1), **kstar(v)} for n, v in y.items()}
(H / "results/kstar_same_pool.json").write_text(json.dumps(res, indent=1), encoding="utf-8"); print(json.dumps(res, indent=1))
