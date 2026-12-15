"""The one run on V3. Rules: results/plan.md.

Usage (WSL): python scripts/v3.py rules | freeze | collect [--smoke] | reseed
rules: fit and print the trust models. freeze: writes results/freeze.json. collect: needs that file. --smoke runs stored development pairs through the same code.
reseed: after the run, the frozen method alone again with other random seeds (same matches); reported only.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parents[1]
E, OLD, FUNNEL = H.parent, H.parent / "2026-12-11_registration-accept", H.parent / "2026-12-10_candidate-funnel"
R = E.parent
sys.path[:0] = [str(H / "scripts"), str(OLD / "scripts"), str(FUNNEL / "scripts")]
from trust_model import K, QUANTILES, basis, ridge_logistic, threshold, train, used_pairs

TARGET, SHIFT = 0.035, 7_000_000  # SHIFT: seed offset of the repeat, as in the earlier repeats
MODELS = {"main": (K, QUANTILES, 10.0), "refit": (K[:3], QUANTILES, 1.0), "lead": (("lead",), (), 1.0)}  # inputs, hinges, ridge; the controls use the setting that suits them best on the 40 spaces
OWN = ("fragments", "f2c", "truth_level", "build", "trust_model", "v3", "v3_report", "v3_recheck", "final_v3")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rules():
    """Models and thresholds from the 40 used spaces, by the rehearsed procedure (out-of-space scores for the threshold, all spaces for the final fit)."""
    from v3_report import trust
    D = used_pairs()
    sp, ok = D["space"], D["ok"]
    out = {"score": {"threshold": float(threshold(D["score"], ok, sp, TARGET, "spaces"))}}
    for name, (v, hinges, lam) in MODELS.items():
        X, c = D["X"][:, [K.index(k) for k in v]], np.zeros(len(ok))
        for s in np.unique(sp):
            i = sp == s
            c[i] = train(X[~i], ok[~i], hinges, lam)(X[i])
        knots = [sorted({float(a) for a in np.quantile(X[:, j], hinges)}) if hinges else [] for j in range(len(v))]
        B = basis(X, knots)
        f, mu, sd = ridge_logistic(B, ok, lam), B.mean(0), B.std(0) + 1e-12
        w0 = float(f(mu[None])[0])
        out[name] = {"inputs": list(v), "knots": knots, "mean": mu.tolist(), "std": sd.tolist(), "weights": [float(f((mu + sd * e)[None])[0] - w0) for e in np.eye(len(mu))], "intercept": w0, "threshold": float(threshold(c, ok, sp, TARGET, "spaces"))}
        assert np.allclose(trust({k: X[:50, j] for j, k in enumerate(v)}, out[name]), f(B[:50]))
        a = c >= out[name]["threshold"]
        print(name, f"accepts {100 * a.mean():.1f}% of the calibration pairs with {100 * (1 - ok[a]).mean():.2f}% wrong; threshold {out[name]['threshold']:.4f}")
    a = D["score"] >= out["score"]["threshold"]
    print("score", f"accepts {100 * a.mean():.1f}% with {100 * (1 - ok[a]).mean():.2f}% wrong;", len(ok), "pairs,", len(np.unique(sp)), "spaces")
    return out


def data():
    """Pair files in a fixed order; the position is the pair id that seeds the subsampling."""
    split = json.loads((H / "results/split.json").read_text())
    root = R / "04_data/processed/sun3d_v3"
    files = [root / "pairs" / f"{s}-{p['src']}-{p['tgt']}.npz" for s in split["spaces"] for p in json.loads((H / f"results/spaces/{s}.json").read_text())["pairs"]]
    return files, root / "fragments"


def digest(files, root):
    h = hashlib.sha256()
    for p in files:
        with np.load(p) as z:
            h.update(p.name.encode() + bytes.fromhex(sha(p)) + b"".join(bytes.fromhex(sha(root / str(z[k]))) for k in ("src", "tgt")))
    for s in sorted({p.name.rsplit("-", 2)[0] for p in files}):  # registered poses the truth and the fragments come from
        h.update(s.encode() + bytes.fromhex(sha(H / f"results/f2c_new/{s}.npz")))
    return h.hexdigest()


def code():
    old = json.loads((OLD / "results/v2/freeze.json").read_text(encoding="utf-8"))["sha256"]
    for f, v in old.items():  # nothing of the method or of the controls may have changed since V2
        assert sha((FUNNEL / f).resolve()) == v, f
    later = {f"old/{f}": sha(OLD / f) for f in ("scripts/final.py", "scripts/final_report.py")} | {"funnel/scripts/usedhalf.py": sha(FUNNEL / "scripts/usedhalf.py")}  # used by the final test
    return old | later | {f"v3/{f}": sha(H / f) for f in [f"scripts/{n}.py" for n in OWN] + ["results/plan.md", "results/split.json", "results/spaces.json", "results/check_f2c.json", "results/prelock.json"]}


def freeze():
    dst = H / "results/freeze.json"
    assert not dst.exists(), "already frozen"
    plan, reviews = H / "results/plan.md", [H / "reviews" / n for n in ("final_codex.md", "final_antigravity.md")]
    assert plan.read_bytes() == (H / "reviews/final_plan_reviewed.md").read_bytes(), "the plan differs from the copy sent for review"
    lock = json.loads((H / "results/prelock.json").read_text(encoding="utf-8"))["sha256"]
    assert all(sha(H / f) == v for f, v in lock.items()), "a file locked before any new space was looked at has changed"
    acc = json.loads((H / "results/check_f2c.json").read_text(encoding="utf-8"))
    assert acc["accepted"] is True and len(acc["sequences"]) == 6, "the truth pipeline did not pass on the six known sequences"
    for r in reviews:  # both reviews read that copy and end with the verdict
        assert r.exists() and r.stat().st_mtime > plan.stat().st_mtime, f"{r.name} missing or older than the plan"
        assert [l.strip(" *。`") for l in r.read_text(encoding="utf-8").splitlines() if l.strip()][-1] == "可冻结", f"{r.name} does not say 可冻结"
    files, root = data()
    dst.write_text(json.dumps({"reviews": {r.name: sha(r) for r in reviews} | {"final_plan_reviewed.md": sha(H / "reviews/final_plan_reviewed.md"), "final_prompt.txt": sha(H / "reviews/final_prompt.txt")}, "rules": rules(), "target": TARGET, "pairs": len(files), "data_sha256": digest(files, root), "sha256": code(), "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1), encoding="utf-8")
    print("frozen", len(files), "pairs", sha(dst))


def collect(smoke):
    import torch
    import transfer as t
    from extract_dev_fpfh import load_pth
    from holdout import only_process, subsample_indices
    from v2 import DEV, Everything, save
    if smoke:
        source, frozen, out = t.pairs("dev", 24), "smoke", H / "results/smoke"
    else:
        z, frozen = json.loads((H / "results/freeze.json").read_text(encoding="utf-8")), sha(H / "results/freeze.json")
        files, root = data()
        assert code() == z["sha256"] and digest(files, root) == z["data_sha256"], "something changed after the freeze"
        assert not (H / "results/DONE").exists(), "V3 has already been run"
        lock, out = only_process("V3"), H / "results/pairs"
        runs = H / "results/runs.log"  # the first start and at most three restarts, each written down
        n = len(runs.read_text(encoding="utf-8").splitlines()) if runs.exists() else 0
        assert n < 4, "already started four times: the plan ends V3 without a verdict"
        with open(runs, "a", encoding="utf-8") as h:
            h.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} start {n + 1}, {len(list(out.glob('*.npz'))) if out.exists() else 0} pairs already stored\n")

        def stream():
            for i, p in enumerate(files):
                if not (out / f"{i:05d}.npz").exists():
                    with np.load(p) as w:
                        j = subsample_indices(len(w["kpts_src"]), i, 5000, mode="random_seeded")
                        X, Y = (torch.tensor(load_pth(root / str(w[k])), device=DEV) for k in ("src", "tgt"))
                        yield f"{i:05d}", {"kpts_src": w["kpts_src"][j], "kpts_dst": w["kpts_dst"][j], "trans_gt": w["trans_gt"]}, X, Y, {"scene": str(w["scene"]), "building": str(w["building"]), "dataset": "lo" if float(w["overlap"]) <= 0.3 else "hi", "overlap": float(w["overlap"]), "suspect": bool(w["suspect"]), "file": p.name}, i
        source = stream()
    out.mkdir(parents=True, exist_ok=True)
    run, t0 = Everything(None), time.time()
    for n, (k, q, X, Y, meta, i) in enumerate(source, 1):
        r = run(q["kpts_src"], q["kpts_dst"], X, Y, q["trans_gt"], i)
        save(out / f"{k}.npz", freeze=frozen, **{**meta, **r})
        if smoke:
            with np.load(OLD / f"results/v2/smoke/{k}.npz") as w:
                assert np.allclose(w["pose"], r["pose"]) and (w["native_refined"] == r["native_refined"]).all() and all(abs(float(w[q]) - r[q]) < 1e-5 for q in K), k
        elif n % 100 == 0:
            print(n, round(time.time() - t0), flush=True)
    if not smoke:
        assert len(list(out.glob("*.npz"))) == len(files)
        (H / "results/DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print("DONE", "smoke: 24 pairs equal the V2 smoke run" if smoke else "", round(time.time() - t0), flush=True)


def reseed():
    """Same pairs and matches, other seeds inside the method; written to results/reseed."""
    import torch
    import transfer  # noqa: F401, puts the folder of extract_dev_fpfh on the path, as in collect
    from holdout import subsample_indices
    from extract_dev_fpfh import load_pth
    from reliable import answer
    from v2 import DEV, save
    z = json.loads((H / "results/freeze.json").read_text(encoding="utf-8"))
    files, root = data()
    assert (H / "results/DONE").exists() and code() == z["sha256"] and digest(files, root) == z["data_sha256"]
    out, t0 = H / "results/reseed", time.time()
    out.mkdir(exist_ok=True)
    for i, p in enumerate(files):
        if (out / f"{i:05d}.npz").exists():
            continue
        with np.load(p) as w:
            j = subsample_indices(len(w["kpts_src"]), i, 5000, mode="random_seeded")
            s, d = (torch.tensor(w[k][j], device=DEV) for k in ("kpts_src", "kpts_dst"))
            X, Y = (torch.tensor(load_pth(root / str(w[k])), device=DEV) for k in ("src", "tgt"))
            G, low = np.asarray(w["trans_gt"], float), float(w["overlap"]) <= 0.3
        T, v, _ = answer(s, d, X, Y, SHIFT + i)
        P = T.cpu().numpy().astype(float)
        right = bool(np.degrees(np.arccos(np.clip((np.trace(P[:3, :3].T @ G[:3, :3]) - 1) / 2, -1, 1))) <= 15 and np.linalg.norm(P[:3, 3] - G[:3, 3]) <= 0.3)
        save(out / f"{i:05d}.npz", pose=P, truth=G, ok=right, dataset="lo" if low else "hi", **v)
        torch.cuda.empty_cache()
    print("DONE reseed", len(files), round(time.time() - t0), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["rules", "freeze", "collect", "reseed"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    collect(a.smoke) if a.what == "collect" else globals()[a.what]()
