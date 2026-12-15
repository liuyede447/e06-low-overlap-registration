"""Round 3, step 0: does the descriptor term add a net rescue on top of the fixed B0 score? Rules: results/descriptor_ablation/plan.md.

Usage: python scripts/descriptor_ablation_step0.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from pool_selection import compare, feats
from score_design import fit

B0 = ("lbij", "lov10", "free")


def load(folder, subset=None):
    R = []
    for p in sorted((HERE / folder).glob("*.npz")):
        with np.load(p) as z:
            r = {k: z[k] for k in z.files} | {"id": p.stem}
        r["scene"], r["dataset"] = str(r["scene"]), str(r["dataset"])
        if subset in (None, r["dataset"]):
            R.append(r)
    return R


def fit_extra(base, xs, oks, l2=0.5):
    """One non-negative weight on x with the rest of the score fixed; same conditional logit and penalty as score_design.fit."""
    use = [(b, x, o) for b, x, o in zip(base, xs, oks) if o.any() and not o.all()]
    sd = np.concatenate([x for _, x, _ in use]).std() + 1e-9

    def nll(w):
        f = 0.5 * l2 * w * w
        for b, x, o in use:
            s = b + w * x / sd
            m = s.max()
            f -= np.log(np.exp(s[o] - m).sum() + 1e-300) - np.log(np.exp(s - m).sum())
        return f

    lo, hi, g = 0.0, 20.0, (5 ** 0.5 - 1) / 2  # the objective is close to unimodal; a coarse grid picks the bracket first
    grid = np.linspace(lo, hi, 81)
    i = int(np.argmin([nll(w) for w in grid]))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, 80)]
    for _ in range(25):
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        lo, hi = (lo, b) if nll(a) < nll(b) else (a, hi)
    return (lo + hi) / 2 / sd


def main():
    R = load("results/descriptor_ablation/pairs", "dev_lo")
    assert len(R) == 653, len(R)
    sc, ok = np.array([r["scene"] for r in R]), [r["ok"] for r in R]
    X, d = [feats(r["bij"], r["e"], B0) for r in R], [r["desc"].astype(float) for r in R]
    h0, h1, W, pick0 = np.zeros(653), np.zeros(653), {}, np.zeros(653, int)
    for s in np.unique(sc):
        tr = np.flatnonzero(sc != s)
        w = fit([X[i] for i in tr], [ok[i] for i in tr])
        v = fit_extra([X[i] @ w for i in tr], [d[i] for i in tr], [ok[i] for i in tr])
        W[s] = [*map(float, w), float(v)]
        for i in np.flatnonzero(sc == s):
            b = X[i] @ w
            pick0[i] = b.argmax()
            h0[i], h1[i] = ok[i][pick0[i]], ok[i][(b + v * d[i]).argmax()]
    net = int((h1 - h0).sum())
    out = {"B0": 100 * h0.mean(), "B0+desc": 100 * h1.mean(), "pool": 100 * np.mean([o.any() for o in ok]), "net_rescue": net, "pass": net >= 7, "compare": compare(h1, h0, sc), "weights": W}
    both = np.array([o.any() and not o.all() for o in ok])
    win = np.array([d[i][ok[i]].max() > d[i][~ok[i]].max() if both[i] else False for i in range(653)])
    out["desc_prefers_correct"] = {n: [int(win[m].sum()), int(m.sum())] for n, m in (("B0 wrong", both & (h0 == 0)), ("B0 right", both & (h0 == 1)))}
    T = {r["id"]: r for r in json.loads((HERE / "results/descriptor_ablation/probe/terms.json").read_text(encoding="utf-8")) if sum(r["diff"]) <= 0}
    c = [(r["desc_with_gt"][-1] > r["desc_with_gt"][p], not o[p]) for r, p, o in zip(R, pick0, ok) if r["id"] in T]
    out["89 pairs: desc prefers aligned truth over a wrong B0 choice"] = [sum(a for a, b in c if b), sum(b for _, b in c), len(c)]
    out["mean -ln u of wrong candidates"] = {s: round(float(sum(r["raw1"][~r["ok"]].sum() + r["raw2"][~r["ok"]].sum() for r in R if r["scene"] == s) / sum(r["n1"][~r["ok"]].sum() + r["n2"][~r["ok"]].sum() for r in R if r["scene"] == s)), 3) for s in np.unique(sc)}
    out["mean -ln u of correct candidates"] = round(float(sum(r["raw1"][r["ok"]].sum() + r["raw2"][r["ok"]].sum() for r in R) / sum(r["n1"][r["ok"]].sum() + r["n2"][r["ok"]].sum() for r in R)), 3)
    out["median n per direction, correct / wrong"] = [[float(np.median(np.concatenate([r[k][m(r)] for r in R]))) for k in ("n1", "n2")] for m in (lambda r: r["ok"], lambda r: ~r["ok"])]
    out["by_scene"] = {s: [int((sc == s).sum()), round(100 * h0[sc == s].mean(), 2), round(100 * h1[sc == s].mean(), 2)] for s in np.unique(sc)}
    (HERE / "results/descriptor_ablation/step0.json").write_text(json.dumps(out, indent=1, default=lambda v: v.item()), encoding="utf-8")
    print(json.dumps(out, indent=1, default=lambda v: v.item()))


if __name__ == "__main__":
    main()
