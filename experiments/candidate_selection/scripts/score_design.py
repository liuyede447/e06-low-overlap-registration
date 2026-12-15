"""Offline score design on the stored evidence (development split). Every weight is fitted leave-one-scene-out.

Usage: python -I scripts/score_design.py [--subset lo]
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
F = ("ov5", "ov10", "free", "agree", "back")


def load(subset):
    out = []
    for p in sorted((ROOT / "results/evidence/pairs").glob("*.npz")):
        try:
            z = np.load(p)
            d = {k: z[k] for k in ("corr", "e0", "e1", "err0", "err1", "svc128", "scene", "dataset", "T0", "T1")}
        except Exception:
            continue  # file still being written
        if str(d["dataset"]) != "dev_" + subset:
            continue
        for k in ("0", "1"):
            d["ok" + k] = (d["err" + k][:, 0] <= 15) & (d["err" + k][:, 1] <= 0.3)
        d["id"], d["scene"] = p.stem, str(d["scene"])
        out.append(d)
    return out


def feats(d, e, names):
    n = len(d["ok0"]) - 1  # the last row is the true pose, used only for the upper bound
    c, e = d["corr"], d["e" + e]
    lb = np.log(np.maximum(c[:, 2], 0.3))
    S = {"lbij": lb - lb[:n].max(), "ov5": e[:, 0] + e[:, 5], "ov10": e[:, 1] + e[:, 6], "free": e[:, 2] + e[:, 7], "agree": e[:, 3] + e[:, 8], "back": e[:, 4] + e[:, 9],
         "lov10": np.log(e[:, 1] + 0.02) + np.log(e[:, 6] + 0.02), "lov5": np.log(e[:, 0] + 0.02) + np.log(e[:, 5] + 0.02)}
    vis = np.maximum(e[:, 3] + e[:, 8] + e[:, 2] + e[:, 7], 1e-3)
    S["vfrac"] = S["free"] / np.maximum(vis, 0.05)
    return np.stack([S[k] for k in names], 1)


def fit(Xs, oks, l2=0.5, it=40):
    """Conditional logit: maximise the probability that the chosen candidate is a correct one."""
    use = [(x, o) for x, o in zip(Xs, oks) if o.any() and not o.all()]
    sd = np.concatenate([x for x, _ in use]).std(0) + 1e-9
    w = np.zeros(len(sd))

    def nll(w):
        f, g, H = 0.5 * l2 * w @ w, l2 * w, l2 * np.eye(len(w))
        for x, o in use:
            x = x / sd
            s = x @ w
            p = np.exp(s - s.max())
            p /= p.sum()
            q = np.where(o, p, 0)
            Q = q.sum() + 1e-12
            q = q / Q
            m, mq = p @ x, q @ x
            f -= np.log(Q)
            g = g + m - mq
            H = H + (x * p[:, None]).T @ x - np.outer(m, m)
        return f, g, H

    f, g, H = nll(w)
    for _ in range(it):
        s, t = np.linalg.solve(H, g), 1.0
        while t > 1e-3:
            f2, g2, H2 = nll(w - t * s)
            if f2 < f:
                break
            t /= 2
        else:
            break
        done = f - f2 < 1e-6
        w, f, g, H = w - t * s, f2, g2, H2
        if done:
            break
    return w / sd


def evaluate(D, e, names, k=512, with_gt=False):
    X = [feats(d, e, names) for d in D]
    ok = [d["ok" + e] for d in D]
    n = [min(len(o) - 1, k) for o in ok]
    sc = np.array([d["scene"] for d in D])
    hit, hgt, W = np.zeros(len(D)), np.zeros(len(D)), {}
    for s in np.unique(sc):
        tr = [i for i in range(len(D)) if sc[i] != s]
        w = W[s] = fit([X[i][:n[i]] for i in tr], [ok[i][:n[i]] for i in tr])
        for i in np.flatnonzero(sc == s):
            v = X[i] @ w
            hit[i] = ok[i][v[:n[i]].argmax()]
            hgt[i] = max(v[-1], -9e9) > v[:n[i]].max() or hit[i]
    return hit, hgt, np.mean(list(W.values()), 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="lo")
    a = ap.parse_args()
    D = load(a.subset)
    print("对数", len(D), "池含正确: 微调前 %.1f 微调后 %.1f" % tuple(100 * np.mean([d["ok" + e][:-1].any() for d in D]) for e in "01"))
    for k in (48, 128, 256, 512):
        print(" 前%d含正确" % k, *["%.1f" % (100 * np.mean([d["ok" + e][:-1][:k].any() for d in D])) for e in "01"])
    base = np.array([d["ok0"][0] for d in D], float)
    svc = np.array([d["ok0"][np.argmax(d["svc128"][: len(d["ok0"]) - 1])] for d in D], float)
    print("bij %.2f  bij+SVC(前128) %.2f" % (100 * base.mean(), 100 * svc.mean()))
    for e in "01":
        for names in (("lbij", "ov10"), ("lbij", "free"), ("lbij", "lov10"), ("lov10", "free"), ("lbij", "lov10", "free"), ("lbij", "lov10", "free", "agree"), ("lbij", "lov10", "lov5", "free", "agree", "back"), ("lbij", "ov10", "ov5", "free", "agree", "back")):
            h, g, w = evaluate(D, e, names)
            print("微调后" if e == "1" else "原位姿", "%-42s" % "+".join(names), "留一场景 %.2f" % (100 * h.mean()), "真值上限 %.2f" % (100 * g.mean()), "比SVC救回%d弄坏%d" % ((h > svc).sum(), (h < svc).sum()), np.round(w, 2))
