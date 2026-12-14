"""The one run on V2. Rules: results/v2/plan.md.

Usage (WSL): python scripts/v2.py same | freeze | collect [--smoke]
same: the module reproduces stored development pairs. freeze: writes results/v2/freeze.json. collect: needs the freeze file.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import signals_report as sr
from calibration_sim import threshold
from reliable import INPUTS, answer, trust
from signals import BASE, C, DEV
import transfer as t
from collect import Controls, both_ways, support
from dense import refine
from hypergct import network, oriented
from method import Residuals
from rival_regscorer import RegScorer

OUT = HERE / "results/v2"
NATIVE = ("turbo_IN", "turbo_MAE", "turbo_MSE", "sc2pcr", "hypergct", "line")
FILES = [f"../2026-12-11_registration-accept/scripts/{f}.py" for f in ("reliable", "reliable_score", "recheck", "signals", "signals_report", "calibration_sim", "v2", "v2_report", "reseed_report", "hypergct", "rival_regscorer")] + ["../2026-12-11_registration-accept/results/v2/plan.md"]
MODELS = {"main": INPUTS, "refit": INPUTS[:3], "lead": ("lead",)}
TARGET = 0.05


def same():
    D = sorted((HERE / "results/signal/dev").glob("*.npz"))[::60]
    want, worst = {p.stem: p for p in D}, 0
    for k, q, X, Y, meta, i in t.pairs("dev", None):
        if k not in want:
            continue
        s, d = (torch.tensor(q[v], device=DEV) for v in ("kpts_src", "kpts_dst"))
        v = answer(s, d, X, Y, i)[1]
        with np.load(want[k]) as z:
            e = max(abs(v[n] - float(z[n])) for n in ("score", "lbij", "lov10", "free", "lead", "rivals", "agree", "back", "cells"))
        worst = max(worst, e)
    print(len(want), "pairs, largest difference in any signal", worst)


def line(ctl, s, d, X, Y):
    """Control `line_fine` of collect.run_pair: correspondence score, view check and surface terms on 72 candidates, full clouds as input."""
    import collect as c
    ctl.cap.clear()
    ctl.f(s, d)
    Phi, pq = c.F.precompute_corr_gemm_features(s, d)
    Uq, inv = torch.unique(d, dim=0, return_inverse=True)
    Us, res = torch.unique(s, dim=0), Residuals(s, d)
    raw, star = ctl.cap["raw"], ctl.cap["cand"][len(ctl.cap["kept"]):]
    every = torch.cat([ctl.irls(x, s, d, Phi, pq, tau_in=0.1, steps=15) for x in torch.cat([raw, star]).split(1000)])
    b = torch.cat([support(res(x), 0.1, inv, len(Uq)) for x in every.split(1000)])
    fine = every[ctl.nms(every, b, max_keep=72, rot_thresh_deg=10.0, trans_thresh=0.2, pre_topk=len(every))]
    return fine[ctl.select(fine, support(res(fine), 0.1, inv, len(Uq)), both_ways(X, Y, c.View(X), c.View(Y), fine), Us, Uq)[1]]


def rules():
    """Models and thresholds from the low-overlap pairs of the development split and V1, by the rehearsed procedure."""
    a, b = sr.load("dev"), sr.load("V1")
    D = {k: np.concatenate([a[k], b[k]]) for k in ("ok", "space", "score", "dataset") + INPUTS}
    m = np.isin(D["dataset"], ["dev_lo", "lo"])
    D = {k: v[m] for k, v in D.items()}
    R = {"score": {"threshold": float(threshold(D["score"], D["ok"], D["space"], TARGET, "spaces"))}}
    for name, v in MODELS.items():
        X, c = np.stack([D[k] for k in v], 1), np.zeros(len(D["ok"]))
        for s in np.unique(D["space"]):
            i = D["space"] == s
            c[i] = sr.fit(X[~i], D["ok"][~i])(X[i])
        f, mu, sd = sr.fit(X, D["ok"]), X.mean(0), X.std(0) + 1e-12
        w0 = f(mu[None])[0]
        w = [float(f((mu + sd * e)[None])[0] - w0) for e in np.eye(len(v))]
        R[name] = {"inputs": list(v), "mean": mu.tolist(), "std": sd.tolist(), "weights": w, "intercept": float(w0), "threshold": float(threshold(c, D["ok"], D["space"], TARGET, "spaces"))}
        assert np.allclose([trust({k: X[j][n] for n, k in enumerate(v)}, R[name]) for j in range(20)], f(X[:20]))
        print(name, "accepts", round(100 * (c >= R[name]["threshold"]).mean(), 1), "% of the calibration pairs with error", round(100 * (1 - D["ok"][c >= R[name]["threshold"]]).mean(), 2), "%; weights", np.round(w, 2))
    # the same inputs plus the logit of RegScorer, development split only: reported, never used to accept
    from reseed_report import read
    Q = read("dev")
    q, v = Q["low"], INPUTS + ("reg_of_frozen",)
    X = np.stack([Q[k][q] for k in v], 1)
    f, mu, sd = sr.fit(X, Q["ok"][q]), X.mean(0), X.std(0) + 1e-12
    w0 = f(mu[None])[0]
    R["with_regscorer"] = {"inputs": list(v), "mean": mu.tolist(), "std": sd.tolist(), "weights": [float(f((mu + sd * e)[None])[0] - w0) for e in np.eye(len(v))], "intercept": float(w0)}
    print("score accepts", round(100 * (D["score"] >= R["score"]["threshold"]).mean(), 1), "%;", len(D["ok"]), "pairs,", len(np.unique(D["space"])), "spaces")
    return R


def freeze():
    from holdout import fragments_digest, sha
    assert not (OUT / "freeze.json").exists(), "already frozen"
    old = json.loads((BASE / "results/freeze.json").read_text(encoding="utf-8"))
    root = t.DATA / "processed/holdout_v2"
    z = {"allowed_splits": ["V2"], "config": old["config"], "rules": rules(), "target": TARGET, "environment": old["environment"], "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
         "inputs": {"V2": {"manifest": sha(root / "manifest.json"), "fragments": fragments_digest(sorted(root.glob("*.npz")))}},
         "sha256": old["sha256"] | {f: sha((BASE / f).resolve()) for f in FILES + ["scripts/transfer.py", "scripts/collect.py", "scripts/baselines_official.py", "scripts/supplement.py"]}}
    (OUT / "freeze.json").write_text(json.dumps(z, indent=1), encoding="utf-8")
    print("frozen", sha(OUT / "freeze.json"))


class Everything:
    """The frozen method, its signals and every control on one pair."""

    def __init__(self, rule=None):
        import turboreg_gpu
        self.ctl, self.net, self.rival, self.rule = Controls(), network("3DMatch", inlier_threshold=0.1), RegScorer(), rule
        self.turbo, self.sc2 = [turboreg_gpu.TurboRegGPU(7000, 0.012, 2000, 0.15, 0.1, m) for m in ("IN", "MAE", "MSE")], t.SC2()

    @torch.no_grad()
    def __call__(self, s, d, X, Y, truth, i):
        s, d = (torch.as_tensor(v, device=DEV) for v in (s, d))
        T, v, f = answer(s, d, X, Y, i)
        P = torch.stack([torch.as_tensor(m.run_reg(s, d)).to(DEV).float() for m in self.turbo] + [self.sc2(s, d, i)[1].float(), self.net(s, d, oriented(X, s), oriented(Y, d), i), line(self.ctl, s, d, X, Y)])
        ok = torch.isfinite(P).all(2).all(1)
        ok &= (torch.linalg.det(torch.nan_to_num(P[:, :3, :3])) - 1).abs() < 0.01
        P = torch.where(ok[:, None, None], P, torch.eye(4, device=DEV))
        R, ok = refine(P, f["A"].S[:C.n_probe], f["A"].N[:C.n_probe], f["B"], steps=C.dense_steps), ok.cpu().numpy()
        reg = self.rival(X, Y, f["T1"], i).cpu().numpy()
        G = torch.tensor(np.asarray(truth), dtype=torch.float64, device=DEV)  # the true pose is used from here on only
        r = {"n": len(s), "pose": T.cpu().numpy(), "truth": G.cpu().numpy(), **v, "bij": f["bij"].cpu().numpy(), "e": f["e"].cpu().numpy(), "T1": f["T1"].cpu().numpy(), "best": int(f["best"]), "reg": reg, "ok": bool(t.good(T[None], G)[0]), "ok1": t.good(f["T1"], G),
             "native_pose": P.cpu().numpy(), "native_raw": t.good(P, G) & ok, "native_refined": t.good(R, G) & ok, "native_refined_pose": R.cpu().numpy(), "native_found": ok}
        if self.rule:
            r |= {f"trust_{m}": trust(v, self.rule[m]) for m in MODELS}
        torch.cuda.empty_cache()
        return r


def save(path, **r):
    tmp = path.with_suffix(".partial")
    with open(tmp, "wb") as h:
        np.savez_compressed(h, **r)
    tmp.replace(path)


def collect(smoke):
    from holdout import read_pair, release
    if smoke:  # code path only, on stored development pairs
        source, frozen, rule, out = t.pairs("dev", 24), "smoke", None, OUT / "smoke"
    else:
        _, files, frozen = release("V2", OUT / "freeze.json")
        assert not (OUT / "DONE").exists(), "V2 has already been run"
        rule, out = json.loads((OUT / "freeze.json").read_text(encoding="utf-8"))["rules"], OUT / "pairs"
        source = ((p.stem, *read_pair(p), int(p.stem)) for p in files if not (out / p.name).exists())
    out.mkdir(parents=True, exist_ok=True)
    run, t0 = Everything(rule), time.time()
    for n, (k, q, X, Y, meta, i) in enumerate(source, 1):
        r = run(q["kpts_src"], q["kpts_dst"], X, Y, q["trans_gt"], i)
        save(out / f"{k}.npz", scene=meta["scene"], dataset=meta["dataset"], freeze=frozen, **r)
        if smoke:
            with np.load(BASE / f"results/round1/pairs/{k}.npz") as z, np.load(HERE / f"results/signal/dev/{k}.npz") as w:
                print(k, "line as stored", bool(z["ctl_ok0"][4]) == bool(r["native_raw"][5]) and bool(z["ctl_ok1"][4]) == bool(r["native_refined"][5]), "signals as stored", max(abs(r[q] - float(w[q])) for q in ("score", "lead", "agree", "back", "cells")), "raw", r["native_raw"].astype(int), "refined", r["native_refined"].astype(int), "frozen", r["ok"], "RegScorer", bool(r["ok1"][r["reg"].argmax()]), "peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)
        elif n % 100 == 0:
            print(n, round(time.time() - t0), flush=True)
    if not smoke:
        assert len(list(out.glob("*.npz"))) == len(files)
        (OUT / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print("DONE", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["same", "freeze", "collect"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    collect(a.smoke) if a.what == "collect" else globals()[a.what]()
