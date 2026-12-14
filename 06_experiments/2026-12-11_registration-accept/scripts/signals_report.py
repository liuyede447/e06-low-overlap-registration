"""Judgement of the signal test. Rules: results/signal/plan.md. Usage: python scripts/signals_report.py dev|V1"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
BASE = HERE.parent / "2026-12-10_candidate-funnel"
sys.path.insert(0, str(BASE / "scripts"))
from make_split import space

OUT = HERE / "results/signal"
OLD, NEW = ("lbij", "lov10", "free"), ("lead", "agree", "back", "lcells")
FOLDER = {"dev": "dev_fpfh", "V1": "holdout_v1"}


def load(split, root=OUT, n={"dev": 1331, "V1": 1313}):
    R = []
    for p in sorted((root / split.lower()).glob("*.npz")):
        with np.load(p) as z:
            r = {k: z[k].item() if z[k].ndim == 0 else z[k] for k in z.files}
        with np.load(BASE.parents[1] / f"04_data/processed/{FOLDER[split]}/{p.stem}.npz") as z:
            r["overlap"] = float(z["overlap"])
        R.append(r | {"id": p.stem, "lcells": np.log1p(r["cells"]), "space": space(r["scene"])})
    assert len(R) == n[split], len(R)
    D = {k: np.array([r[k] for r in R]) for k in R[0]}
    D["ok"] = D["ok"].astype(float)
    return D


def fit(X, y, lam=1.0):
    """Logistic regression on standardised inputs; the intercept is not penalised."""
    m, s = X.mean(0), X.std(0) + 1e-12
    Z = np.c_[(X - m) / s, np.ones(len(X))]
    w, P = np.zeros(Z.shape[1]), np.diag([lam] * X.shape[1] + [0.0])
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(Z @ w, -35, 35)))
        step = np.linalg.solve(Z.T @ (Z * (p * (1 - p))[:, None]) + P + 1e-9 * np.eye(len(w)), Z.T @ (y - p) - P @ w)
        w += step
        if np.abs(step).max() < 1e-9:
            break
    return lambda Q: np.c_[(Q - m) / s, np.ones(len(Q))] @ w


def curve(ok, c):
    """Accepted counts and errors at the end of every block of equal values, best first."""
    o = np.argsort(-c, kind="stable")
    end = np.flatnonzero(np.r_[np.diff(c[o]) != 0, True])
    return end + 1, np.cumsum(1 - ok[o])[end], o


def area(ok, c):
    """Mean error rate over all accepted counts in percent; errors inside a block of equal values are spread evenly."""
    n, e, _ = curve(ok, c)
    k = np.arange(1, len(ok) + 1)
    return 100 * float((np.interp(k, np.r_[0, n], np.r_[0, e]) / k).mean())


def excess(ok, c):
    return area(ok, c) - area(ok, ok)


def accept(ok, c, risk):
    n, e, _ = curve(ok, c)
    g = np.flatnonzero(e / n <= risk)
    return 100 * n[g[-1]] / len(ok) if len(g) else 0.0


def errors_in_top(ok, c, k):
    n, e, _ = curve(ok, c)
    return float(np.interp(k, np.r_[0, n], np.r_[0, e]))


def predictions(D, V=None):
    """Signals for every pair: out-of-space on the development split, or from the whole development split for V."""
    sets = {"main": OLD + NEW, "refit": OLD} | {f"main_without_{k}": tuple(v for v in OLD + NEW if v != k) for k in NEW}
    X, T = (lambda A, v: np.stack([A[k] for k in v], 1)), D if V is None else V
    P = {}
    for name, v in sets.items():
        if V is not None:
            P[name] = fit(X(D, v), D["ok"])(X(V, v))
            continue
        P[name] = np.zeros(len(D["ok"]))
        for s in np.unique(D["space"]):
            te = D["space"] == s
            P[name][te] = fit(X(D, v)[~te], D["ok"][~te])(X(D, v)[te])
    return {"score": T["score"]} | P | {"only_" + k: (-1 if k == "free" else 1) * T[k] for k in OLD + NEW}


def intervals(T, P, m, names, draws):
    """Paired bootstrap of the area difference main - other over physical spaces."""
    sp, rng = np.unique(T["space"][m]), np.random.default_rng(2026)
    ix = [np.flatnonzero(m & (T["space"] == s)) for s in sp]
    E = {k: [] for k in names}
    for _ in range(draws):
        u = np.concatenate([ix[j] for j in rng.integers(0, len(ix), len(ix))])
        a = area(T["ok"][u], P["main"][u])
        for k in names:
            E[k].append(a - area(T["ok"][u], P[k][u]))
    return {k: np.quantile(v, [0.025, 0.975]).tolist() for k, v in E.items()}


def judge(split, T, P, draws=10000):
    ov, ok, sp = T["overlap"], T["ok"], T["space"]
    G = {"0.1-0.3": (ov > 0.1) & (ov <= 0.3), "0.1-0.2": (ov > 0.1) & (ov <= 0.2), "0.2-0.3": (ov > 0.2) & (ov <= 0.3), "0.3-1": ov > 0.3, "all": np.ones(len(ok), bool)}
    res = {"flags_changed": int(T["flip"].sum()), "groups": {}}
    for g, m in G.items():
        res["groups"][g] = {"n": int(m.sum()), "errors": int((1 - ok[m]).sum()), "ideal": area(ok[m], ok[m]),
                            "signals": {k: {"area": area(ok[m], c[m]), "excess": excess(ok[m], c[m])} | {f"accept_at_{int(100 * a)}pct": accept(ok[m], c[m], a) for a in (0.03, 0.05, 0.10)} for k, c in P.items()}}
    low, wide, U, rivals = G["0.1-0.2"], G["0.1-0.3"], np.unique(sp), ("score", "refit")
    gain = lambda m, k: 1 - excess(ok[m], P["main"][m]) / excess(ok[m], P[k][m])
    ahead = lambda m, k: accept(ok[m], P["main"][m], 0.05) - accept(ok[m], P[k][m], 0.05)
    res["relative_gain_low"] = {k: gain(low, k) for k in rivals}
    res["worst_gain_low_without_one_space"] = {k: min(gain(low & (sp != s), k) for s in U) for k in rivals}
    res["accept_gain_low"] = {k: ahead(low, k) for k in rivals}
    res["worst_accept_gain_low_without_one_space"] = {k: min(ahead(low & (sp != s), k) for s in U) for k in rivals}
    res["area_difference_wide"] = {k: {"delta": area(ok[wide], P["main"][wide]) - area(ok[wide], P[k][wide])} for k in rivals}
    for k, v in intervals(T, P, wide, rivals, draws).items():
        res["area_difference_wide"][k]["ci95_space"] = v
    res["by_space_low"] = {str(s): {"n": int((low & (sp == s)).sum()), "errors": int((1 - ok[low & (sp == s)]).sum())} | {k: area(ok[low & (sp == s)], P[k][low & (sp == s)]) for k in ("main",) + rivals} for s in U if (low & (sp == s)).any()}
    prob = 1 / (1 + np.exp(-P["main"]))
    res["calibration"] = [{"n": len(b), "predicted": float(prob[b].mean()), "observed": float(ok[b].mean())} for b in np.array_split(np.argsort(prob), 10)]
    res["median_ms"] = dict(zip(("register", "lead", "agree", "back", "cells"), np.median(np.stack(list(T["ms"])), 0).tolist()))
    if split == "dev":
        res["passed"] = bool(all(v >= 0.15 for v in res["relative_gain_low"].values()) and all(v > 0 for v in res["worst_gain_low_without_one_space"].values()))
    else:
        top = {k: errors_in_top(ok[low], P[k][low], 269) for k in ("main",) + rivals}
        res["errors_among_top_269_low"] = top
        res["rules"] = {"1": all(v["ci95_space"][1] < 0 for v in res["area_difference_wide"].values()), "2": all(v >= 0.25 for v in res["relative_gain_low"].values()),
                        "3": all(v >= 15 for v in res["accept_gain_low"].values()) and all(v >= 5 for v in res["worst_accept_gain_low_without_one_space"].values()), "4": top["main"] <= 17 and top["main"] < top["refit"]}
        res["rules"] = {k: bool(v) for k, v in res["rules"].items()}
        res["passed"] = all(res["rules"].values())
        res["verdict"] = "worth confirming on V2" if res["passed"] else "useful signal, below the preset size" if res["rules"]["1"] else "preset standard not met"
    assert res["flags_changed"] <= 0.005 * len(ok), "the replay differs from the archive"
    return res


def show(v):
    return {k: show(x) for k, x in v.items()} if isinstance(v, dict) else [show(x) for x in v] if isinstance(v, list) else round(v, 3) if isinstance(v, float) else v


if __name__ == "__main__":
    from signals import digest
    split = sys.argv[1]
    assert (OUT / "code.sha256").read_text() == digest(), "code or plan changed since the run"
    D = load("dev")
    T = D if split == "dev" else load("V1")
    r = judge(split, T, predictions(D, None if split == "dev" else T))
    (OUT / ("gate1.json" if split == "dev" else "gate2.json")).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in show(r).items():
        if k == "groups":
            for g, x in v.items():
                print(f"== {g} n {x['n']} errors {x['errors']} ideal {x['ideal']}", *(f"\n   {a}: {b}" for a, b in x["signals"].items()))
        else:
            print(k, v)
