"""Judgement of the KITTI test. Rules: results/kitti/plan.md. Usage: python scripts/kitti_report.py debug|tune|check"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
BASE = HERE.parent / "candidate_selection"
sys.path[:0] = [str(HERE / "scripts"), str(BASE / "scripts")]
from pool_selection import NAMES, RUN, feats, fit, load
from supplement import arrays, masked, train_dense, train_hard

OUT, NATIVE = HERE / "results/kitti", ("sc2pcr", "turbo_MAE", "turbo_MAE_wide", "hypergct")
LIMIT = {"10m": 0.6, "lc0": 0.6, "lc1": 1.2, "lc2": 1.8}  # metres; the stored errors are in units of 6 m
PUBLISHED = {"sc2pcr": (95.84, 61.86, 18.25), "hypergct": (97.05, 72.46, 25.95)}


def rows(part):
    R = []
    for p in sorted((OUT / part).glob("*.npz")):
        with np.load(p) as z:
            R.append({k: z[k] for k in z.files})
    n = len(json.loads((OUT / "split.json").read_text())[part])
    assert len(R) == n, (len(R), n)
    return R


def good(err, sub, strict):
    return (err[..., 0] <= 5) & (6 * err[..., 1] <= (0.6 if strict else LIMIT[sub]))


def outcomes(R, strict, w_new=None):
    """Correct (1) or not (0) for every method; w_new maps a group to refitted weights."""
    w = np.array([json.loads((BASE / "results/freeze.json").read_text(encoding="utf-8"))["config"]["weights"][n] for n in NAMES])
    AD = [arrays(r) for r in load(RUN) if r["dataset"] == "dev_lo"]
    wd, (th, wh), wf = train_dense(AD), train_hard(AD), fit([a["X"][:, :2] for a in AD], [a["ok"] for a in AD])
    H = []
    for r in R:
        sub, ok = str(r["sub"]), good(r["err1"], str(r["sub"]), strict)
        x = feats(r["bij"], r["e"], NAMES)
        assert int((x @ w).argmax()) == int(r["best"]) or np.isclose((x @ w).max(), (x @ w)[int(r["best"])], atol=1e-3)
        m, okm = masked({"X": x, "conflict": r["e"][:, 2] + r["e"][:, 7], "ok": ok}, th)
        h = {"frozen": ok[int(r["best"])], "no_free": ok[(x[:, :2] @ wf).argmax()], "hard": okm[(m @ wh).argmax()], "no_support": ok[(x[:, 1:] @ wd).argmax()], "support": ok[r["bij"].argmax()], "pool72": ok.any()}
        if w_new is not None:
            h["adapted"] = ok[(x @ w_new[int(r["group"])]).argmax()]
        for v in ("raw", "refined"):
            h |= {f"{n}_{v}": good(r[f"native_{v}"][i], sub, strict) and r["native_found"][i] for i, n in enumerate(NATIVE)}
        H.append(h)
        for n in NATIVE:  # the better of the two versions is chosen per subset below
            assert n + "_raw" in h
    return {k: np.array([h[k] for h in H], float) for k in H[0]}


def compare(x, y, grp, m, draws=10000):
    """Paired difference in points with an interval over groups of linked scans."""
    e, g = 100 * (x - y)[m], grp[m]
    u, j = np.unique(g, return_inverse=True)
    tot, n = np.bincount(j, e), np.bincount(j)
    W = np.random.default_rng(2026).multinomial(len(u), np.full(len(u), 1 / len(u)), draws)
    q = (W @ tot) / (W @ n)
    return {"delta_pp": float(e.mean()), "ci95_groups": np.quantile(q, [0.025, 0.975]).tolist(), "better": int((e > 0).sum()), "worse": int((e < 0).sum()), "n": len(e), "groups": len(u)}


def verdict(u, s):
    N = [f"{n}_{v}" for n in NATIVE for v in ("raw", "refined")]
    best = lambda k: max(u["recall"][n][k] for n in N)
    return {"1": all(u["far"][n]["delta_pp"] >= 5 and u["far"][n]["ci95_groups"][0] > 0 for n in N) and all(u["recall"][u["name"]][k] >= best(k) for k in ("lc1", "lc2")),
            "2": all(u["near"][n]["ci95_groups"][0] > -1 for n in N), "3": all(s["far"][n]["ci95_groups"][0] > 0 for n in N), "4": u["far"]["support"]["ci95_groups"][0] > 0, "5": all(u["recall"][u["name"]][k] >= v for k, v in (("lc0", 90), ("lc1", 60), ("lc2", 20))), "at least 5 points": all(u["far"][n]["ci95_groups"][0] > 5 for n in N)}


def report(part, R, w_new=None, name="frozen"):
    sub, grp = np.array([str(r["sub"]) for r in R]), np.array([int(r["group"]) for r in R])
    far, near = np.isin(sub, ["lc1", "lc2"]), sub == "lc0"
    res = {"truth_free_median": float(np.median([r["truth_e"][2] + r["truth_e"][7] for r in R])), "labels_agree_lc0_10m": bool(all(int(r["inliers"]) == int(r["labels"]) for r in R if str(r["sub"]) in ("lc0", "10m")))}
    for strict in (False, True):
        H = outcomes(R, strict, w_new)
        z = res["strict" if strict else "usual"] = {"name": name, "recall": {k: {s: 100 * v[sub == s].mean() for s in LIMIT if (sub == s).any()} for k, v in H.items()}}
        for tag, m in (("far", far), ("near", near)):
            if m.any():
                z[tag] = {k: compare(H[name], H[k], grp, m) for k in H if k != name and k != "pool72"}
                z[tag + "_strongest"] = max((f"{n}_{v}" for n in NATIVE for v in ("raw", "refined")), key=lambda k: H[k][m].mean())
    return res


def refit_by_group(R):
    """Leave-one-group-out weights from the pairs of the two far subsets."""
    A = [(feats(r["bij"], r["e"], NAMES), good(r["err1"], str(r["sub"]), False)) for r in R]
    g, far = np.array([int(r["group"]) for r in R]), np.array([str(r["sub"]) != "lc0" for r in R])
    train = lambda m: fit([A[i][0] for i in np.flatnonzero(m)], [A[i][1] for i in np.flatnonzero(m)])
    return {int(s): train(far & (g != s)) for s in np.unique(g)}, train(far)


if __name__ == "__main__":
    from kitti_test import digest
    part = sys.argv[1]
    assert (OUT / f"{part}.sha256").read_text() == digest(), "code or plan changed since the run"
    R = rows(part)
    res = report(part, R)
    if part == "debug":
        u, t, w = res["usual"]["recall"], *(np.array([f(r) for r in R[:: len(R) // 30][:30]]) for f in (lambda r: r["truth_e"][2] + r["truth_e"][7], lambda r: float(r["wrong_free"])))
        res["sanity"] = {"sc2pcr_recall": max(u["sc2pcr_raw"]["10m"], u["sc2pcr_refined"]["10m"]), "hypergct_recall": max(u["hypergct_raw"]["10m"], u["hypergct_refined"]["10m"]), "truth_conflict": float(np.median(t)), "spoiled_larger": float((w > t).mean()), "spoiled_conflict": float(np.median(w)), "on_rays": float(np.median([float(r["on_rays"]) for r in R]))}
        q = res["sanity"]
        res["sane"] = bool(q["sc2pcr_recall"] >= 97 and q["hypergct_recall"] >= 97 and q["truth_conflict"] <= 0.02 and q["spoiled_larger"] >= 0.8 and res["labels_agree_lc0_10m"])
    if part == "tune":
        by, full = refit_by_group(R)
        res["adapted_cross_fitted"], res["weights"] = report(part, R, by, "adapted"), full.tolist()
    if part == "check":
        w = np.array(json.loads((OUT / "tune.json").read_text())["weights"])
        res["adapted"] = report(part, R, {int(r["group"]): w for r in R}, "adapted")
        for x in (res, res["adapted"]):
            x["rules"] = verdict(x["usual"], x["strict"])
            x["holds"] = all(x["rules"][k] for k in "12345")
        res["verdict"] = "works outdoors without tuning" if res["holds"] else "works after refitting three weights" if res["adapted"]["holds"] else "indoor only"
    (OUT / f"{part}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    show = lambda v: {k: show(x) for k, x in v.items()} if isinstance(v, dict) else [show(x) for x in v] if isinstance(v, list) else round(float(v), 2) if isinstance(v, float) else v
    for k, v in show(res).items():
        if isinstance(v, dict) and "usual" in v:
            print(f"== {k}", {a: b for a, b in v.items() if a not in ("usual", "strict")}, *(f"\n   {c}: {d}" for c, d in v["usual"]["recall"].items()), *(f"\n   far minus {c}: {d}" for c, d in v["usual"]["far"].items()))
        elif isinstance(v, dict) and "recall" in v:
            print(f"== {k}", *(f"\n   {a}: {b}" if a != "recall" else "".join(f"\n   {c}: {d}" for c, d in b.items()) for a, b in v.items()))
        else:
            print(k, v)
    print("published", PUBLISHED)
