"""The frozen method on FPFH and FCGF matches of the four test scenes that were already used. Rules: results/fcgf/plan.md.

Usage (WSL): python scripts/fcgf_test.py collect [--limit N]   |   python scripts/fcgf_test.py report
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

import transfer as t
from dense import Surface, refine
from method import normals, register
from usedhalf import Half
from vdir import vdir_terms

HERE = Path(__file__).resolve().parents[1]
OUT, KINDS, METRICS, C = HERE / "results/fcgf", ("fpfh", "fcgf"), ("IN", "MAE", "MSE"), t.FROZEN
FILES = ["src/dense.py", "src/method.py", "src/vdir.py", "scripts/usedhalf.py", "scripts/transfer.py", "scripts/fcgf_test.py", "scripts/supplement.py", "scripts/pool_selection.py", "results/freeze.json", "results/vdir/result.json", "results/fcgf/plan.md"]
NATIVE = ("turbo_IN", "turbo_MAE", "turbo_MSE", "sc2pcr", "turbo_MAE_6000")
DIGEST = lambda: "\n".join(f"{hashlib.sha256((HERE / f).read_bytes()).hexdigest()}  {f}" for f in FILES) + "\n"


@torch.no_grad()
def collect(limit):
    import turboreg_gpu
    out = OUT / ("pairs" if not limit else "smoke")
    out.mkdir(parents=True, exist_ok=True)
    sha, rec = DIGEST(), OUT / f"{out.name}.sha256"
    assert limit or not rec.exists() or rec.read_text() == sha, "code or plan changed since this run started"
    rec.write_text(sha)
    half, sc2 = Half(), t.SC2()
    many = turboreg_gpu.TurboRegGPU(6000, 0.012, 2000, 0.10, 0.1, "MAE")
    turbo = {k: [turboreg_gpu.TurboRegGPU(7000, 0.012, 2000, r, 0.1, m) for m in METRICS] for k, r in (("fpfh", 0.15), ("fcgf", 0.10))}
    keys, t0 = half.keys(), time.time()
    assert len(keys) == 1721
    for i, key in enumerate(keys):
        if limit and i % (len(keys) // limit):
            continue
        dst = out / f"{i:05d}.npz"
        if dst.exists():
            continue
        X, Y = (half.cloud(key[1], v).to(t.DEV) for v in key[2:])
        g = torch.Generator().manual_seed(i)
        A, B = (Surface(x, normals, n_max=C.n_surface, gen=g) for x in (X, Y))
        r = {"bench": key[0], "scene": key[1], "a": key[2], "b": key[3]}
        for kind in KINDS:
            s, d, gt, n = half.matches(key, kind, i)
            s, d, G = torch.tensor(s, device=t.DEV), torch.tensor(d, device=t.DEV), torch.tensor(gt, dtype=torch.float64, device=t.DEV)
            _, f = register(s, d, X, Y, C, seed=i, full=True)
            near = lambda p, S: S.N[torch.cdist(p, S.S).argmin(1)]
            v = vdir_terms(f["T1"], X, Y, s, near(s, A), d, near(d, B), normals)
            P = torch.stack([torch.as_tensor(m.run_reg(s, d)).to(t.DEV).float() for m in turbo[kind]] + [sc2(s, d, i)[1].float()] + [torch.as_tensor(many.run_reg(*(torch.tensor(x, device=t.DEV) for x in half.matches(key, kind, i, None)[:2]))).to(t.DEV).float()])
            found = torch.isfinite(P).all(2).all(1)
            found &= (torch.linalg.det(torch.nan_to_num(P[:, :3, :3])) - 1).abs() < 0.01
            P = torch.where(found[:, None, None], P, torch.eye(4, device=t.DEV))
            R, F = refine(P, A.S[:C.n_probe], A.N[:C.n_probe], B, steps=C.dense_steps), found.cpu().numpy()
            e = (s.double() @ G[:3, :3].T + G[:3, 3] - d).norm(dim=1)
            r |= {f"{kind}_{k}": x for k, x in {"matches": n, "inliers": int((e < 0.1).sum()), "bij": f["bij"].cpu().numpy(), "e": f["e"].cpu().numpy(), "ok1": t.good(f["T1"], G), "vdir": v.cpu().numpy(),
                                                "raw": t.good(P, G) & F, "refined": t.good(R, G) & F}.items()}
        tmp = dst.with_suffix(".partial")
        with open(tmp, "wb") as h:
            np.savez_compressed(h, **r)
        tmp.replace(dst)
        torch.cuda.empty_cache()
        if limit:
            print(i, key[0], key[1][:20], {k: (r[k + "_matches"], len(r[k + "_bij"])) for k in KINDS}, "peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)
        elif i % 100 == 0:
            print(i, round(time.time() - t0), flush=True)
    print("DONE", round(time.time() - t0), flush=True)


def report():
    from pool_selection import NAMES, ROOT, RUN, feats, fit, load
    from supplement import arrays, masked, train_dense, train_hard
    assert NAMES == ("lbij", "lov10", "free")
    assert (OUT / "pairs.sha256").read_text() == DIGEST(), "code or plan changed since the run"
    R = []
    for p in sorted((OUT / "pairs").glob("*.npz")):
        with np.load(p) as z:
            R.append({k: z[k] for k in z.files})
    assert len(R) == 1721, len(R)
    w = np.array([json.loads((ROOT / "results/freeze.json").read_text(encoding="utf-8"))["config"]["weights"][n] for n in NAMES])
    AD = [arrays(r) for r in load(RUN) if r["dataset"] == "dev_lo"]
    wd, (th, wh) = train_dense(AD), train_hard(AD)
    wv = np.array(json.loads((ROOT / "results/vdir/result.json").read_text(encoding="utf-8"))["weights_all_dev_lo"]["V"])
    sc, lo = np.array([str(r["scene"]) for r in R]), np.array([str(r["bench"]) == "3DLoMatch" for r in R])
    assert lo.sum() == 876

    names = np.unique([f"{r['scene']}/{int(r[v])}" for r in R for v in ("a", "b")])
    ia, ib = (np.searchsorted(names, [f"{r['scene']}/{int(r[v])}" for r in R]) for v in ("a", "b"))
    g, W = np.random.default_rng(2028), np.zeros((10000, len(names)), np.float32)
    for s in np.unique(sc):  # fragments are drawn with replacement inside each scene
        u = np.flatnonzero([n.startswith(s + "/") for n in names])
        W[:, u] = g.multinomial(len(u), np.full(len(u), 1 / len(u)), 10000)

    def ci(x, y, m, level=0.95):
        """Paired difference in percentage points, with the interval over fragments (used for the rules) and over pairs."""
        e, q = 100 * (x - y)[m], [(1 - level) / 2, (1 + level) / 2]
        v = W[:, ia[m]] * W[:, ib[m]]
        n = v.sum(1)
        f = (v @ e.astype(np.float32))[n > 0] / n[n > 0]
        p = e[np.random.default_rng(2026).integers(0, len(e), (10000, len(e)))].mean(1)
        return {"delta_pp": float(e.mean()), "ci_fragments": np.quantile(f, q).tolist(), "ci_pairs": np.quantile(p, q).tolist(), "better": int((e > 0).sum()), "worse": int((e < 0).sum()), "n": len(e)}

    res, bins, P = {}, {"0-14": (0, 15), "15-34": (15, 35), "35-69": (35, 70), "70+": (70, 10**6)}, {}
    for kind in KINDS:
        H, X, OK = [], [], []
        for r in R:
            b, e, ok, v = (r[f"{kind}_{k}"] for k in ("bij", "e", "ok1", "vdir"))
            x = feats(b, e, NAMES)
            m, okm = masked({"X": x, "conflict": e[:, 2] + e[:, 7], "ok": ok}, th)
            raw, ref = v[:, 0] / (v[:, 1] + 1e-5) ** 2, int(b.argmax())
            L = np.stack([-np.log(np.maximum(v[:, 0], 1e-2)), np.log(np.maximum(v[:, 1], 0.5))], 1)
            H.append({"frozen": ok[(x @ w).argmax()], "hard": okm[(m @ wh).argmax()], "vdir": ok[np.where(v[:, 2] < v[ref, 2] / 5, 1e7, raw).argmin()], "vdir_fit": ok[(L @ wv).argmax()], "support": ok[ref], "two": ok[(x[:, 1:] @ wd).argmax()], "two_frozen_weights": ok[(x[:, 1:] @ w[1:]).argmax()], "pool72": ok.any()}
                     | {n: r[kind + "_refined"][j] for j, n in enumerate(NATIVE)} | {n + "_raw": r[kind + "_raw"][j] for j, n in enumerate(NATIVE)})
            X.append(x), OK.append(ok)
        refit = np.zeros(len(R))
        for s in np.unique(sc):
            u = fit([X[i] for i in np.flatnonzero((sc != s) & lo)], [OK[i] for i in np.flatnonzero((sc != s) & lo)])
            for i in np.flatnonzero(sc == s):
                refit[i] = OK[i][(X[i] @ u).argmax()]
        n_in = np.array([int(r[kind + "_inliers"]) for r in R])
        H = {k: np.array([h[k] for h in H], float) for k in H[0]} | {"refit_leave_one_scene_out": refit}
        H["best_of_frozen_and_two_below_35"] = np.where(n_in < 35, np.maximum(H["frozen"], H["two"]), H["frozen"])
        P[kind] = H, n_in
        q = {"recall": {k: {"lo": 100 * v[lo].mean(), "hi": 100 * v[~lo].mean()} for k, v in H.items()}, "true_inliers_quartiles": {"lo": np.quantile(n_in[lo], [0.25, 0.5, 0.75]).tolist(), "hi": np.quantile(n_in[~lo], [0.25, 0.5, 0.75]).tolist()}}
        for part, m in (("lo", lo), ("hi", ~lo)):
            q[part + "_strongest"] = max(NATIVE, key=lambda k: H[k][m].mean())
            q[part + "_frozen_minus"] = {k: ci(H["frozen"], H[k], m, 0.975 if k in ("hard", "vdir_fit") else 0.95) | {"by_scene": {s[:24]: 100 * float((H["frozen"] - H[k])[m & (sc == s)].mean()) for s in np.unique(sc)}} for k in (*NATIVE, "hard", "vdir", "vdir_fit", "support", "two", "two_frozen_weights", "refit_leave_one_scene_out")}
        q["lo_by_true_inliers"] = {k: {"n": int(m.sum())} | {v: 100 * float(H[v][m].mean()) for v in ("frozen", "two", "two_frozen_weights", "refit_leave_one_scene_out", "hard", q["lo_strongest"], "pool72")} | {"two_minus_frozen": ci(H["two"], H["frozen"], m)} for k, (a, b) in bins.items() if (m := lo & (n_in >= a) & (n_in < b)).any()}
        res[kind] = q

    H, n_in = P["fcgf"]
    old = {"/".join(r["pair_id"].split("/")[i].replace("_3dlomatch", "") for i in (0, 2, 3)): r["re"] <= 15 and r["te"] <= 0.3 for r in json.loads((HERE.parent / "feature_preparation/evidence/s1_fcgf/result.json").read_text(encoding="utf-8"))["records"]}
    key = [f"{r['bench']}/{r['scene']}/cloud_bin_{int(r['a'])}+cloud_bin_{int(r['b'])}" for r in R]
    assert all(k in old for k in key), "pairs missing from the archive"
    o = np.array([old[k] for k in key], float)
    new = H["turbo_MAE_6000_raw"]
    res["check_against_archive"] = {p: {"archive": 100 * o[m].mean(), "here": 100 * new[m].mean(), "pairs_that_differ": int((o != new)[m].sum()), "n": int(m.sum())} for p, m in (("lo", lo), ("hi", ~lo))}
    ok = all(abs(v["archive"] - v["here"]) <= 0.5 for v in res["check_against_archive"].values())
    if ok:
        q = res["fcgf"]
        L, U = ([q[p + "_frozen_minus"][k] for k in NATIVE] for p in ("lo", "hi"))
        low = all(v["delta_pp"] >= 2 and v["ci_fragments"][0] > 0 for v in L) and sum(v > 0 for v in q["lo_frozen_minus"][q["lo_strongest"]]["by_scene"].values()) >= 3
        high = all(v["delta_pp"] >= -0.5 for v in U)
        res["A"] = "works" if low and high else "works at low overlap, loses at high overlap" if low else "direction only" if all(v["delta_pp"] > 0 for v in L) else "no advantage"
        res["B"] = {k: "still better" if (c := q["lo_frozen_minus"][k])["ci_fragments"][0] > 0 else "direction only" if c["delta_pp"] > 0 else "no advantage" for k in ("hard", "vdir_fit")}
        n = q["lo_by_true_inliers"].get("15-34")
        gain = q["recall"]["best_of_frozen_and_two_below_35"]["lo"] - q["recall"]["frozen"]["lo"]
        res["C"] = {"oracle_gain_pp": gain, "still_there": bool(n and n["n"] >= 30 and n["two_minus_frozen"]["ci_fragments"][0] > 0 and gain >= 2 and n["refit_leave_one_scene_out"] < n["two"])}
    (OUT / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda v: v.item()), encoding="utf-8")
    show = lambda v: {k: show(x) for k, x in v.items()} if isinstance(v, dict) else [show(x) for x in v] if isinstance(v, list) else round(float(v), 2) if isinstance(v, float) else v
    print("check", show(res["check_against_archive"]), "passed" if ok else "FAILED, no judgement")
    print(*(f"{k}: {show(res[k])}\n" for k in "ABC" if k in res))
    for k in KINDS:
        for a, b in show(res[k]).items():
            print(f"== {k} {a}", *((f"\n   {x}: {y}" for x, y in b.items()) if isinstance(b, dict) else [b]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["collect", "report"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    report() if a.what == "report" else collect(a.limit)
