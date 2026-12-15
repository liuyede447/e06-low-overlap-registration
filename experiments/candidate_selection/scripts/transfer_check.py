"""Follow-up of the transfer test: correspondence support at the refined poses and chance hits. Rules: last section of results/transfer/plan.md.

Usage (WSL): python scripts/transfer_check.py collect --split dev|V1 [--limit N]   |   python scripts/transfer_check.py report
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import transfer as t
from method import Residuals, distinct, register, support

HERE = Path(__file__).resolve().parents[1]
SOURCES = ("sc2", "ransac")


def decoys(split):
    """For every pair, the true pose of another pair of another scene with the closest overlap."""
    if split == "dev":
        rows = [(q["pair_id"].split("/")[1], str(q["scene"]), q["trans_gt"]) for q in t.iter_dev_fpfh("all", 5000, None)]
        files = [t.DATA / f"processed/dev_fpfh/{k}.npz" for k, _, _ in rows]
    else:
        files = sorted((t.DATA / "processed/holdout_v1").glob("*.npz"))
        rows = []
        for p in files:
            with np.load(p) as z:
                rows.append((p.stem, str(z["scene"]), z["trans_gt"]))
    ov = []
    for p in files:
        with np.load(p) as z:
            ov.append(float(z["overlap"]))
    ov, sc = np.array(ov), np.array([r[1] for r in rows])
    return {k: rows[int(np.where(sc == s, np.inf, np.abs(ov - ov[i])).argmin())][2] for i, (k, s, _) in enumerate(rows)}


@torch.no_grad()
def collect(split, limit):
    out = HERE / f"results/transfer/check_{split.lower()}"
    out.mkdir(exist_ok=True)
    fake, sc2, t0, n = decoys(split), t.SC2(), time.time(), 0
    for k, q, X, Y, meta, i in t.pairs(split, limit):
        n += 1
        dst = out / f"{k}.npz"
        if dst.exists():
            continue
        s, d = (torch.tensor(q[v], device=t.DEV) for v in ("kpts_src", "kpts_dst"))
        G, F = (torch.tensor(np.asarray(x), dtype=torch.float64, device=t.DEV) for x in (q["trans_gt"], fake[k]))
        U, inv = torch.unique(d, dim=0, return_inverse=True)
        res, c, r = Residuals(s, d), t.FROZEN, {}
        for name, pool in (("sc2", sc2(s, d, i)[0]), ("ransac", t.ransac(s, d, i)[0])):
            pool = pool[torch.isfinite(pool).all(2).all(1)].float()
            coarse = torch.cat([(((c.tau - res(x)).clamp_min(0) / c.tau) ** 2).sum(1) for x in pool.split(2000)])
            T384 = res.irls(pool[distinct(pool, coarse, c.n_distinct)], c.tau, c.irls_steps)
            t.method.hypotheses = lambda *_: pool
            try:
                f = register(s, d, X, Y, c, seed=i, full=True)[1]
            finally:
                t.method.hypotheses = t.OWN
            r |= {f"{name}_bij": f["bij"].cpu().numpy(), f"{name}_bij1": support(res(f["T1"]), c.tau, inv, len(U)).cpu().numpy(), f"{name}_ok1": t.good(f["T1"], G),
                  f"{name}_hits": [int(t.good(x, G).sum()) for x in (pool, T384, f["T1"])], f"{name}_fake": [int(t.good(x, F).sum()) for x in (pool, T384, f["T1"])]}
        np.savez_compressed(dst, **meta, **r)
        torch.cuda.empty_cache()
        if n % 200 == 0:
            print(n, round(time.time() - t0), flush=True)
    print("DONE", n, round(time.time() - t0), flush=True)


def report():
    from make_split import space
    from pool_selection import NAMES, ROOT, RUN, compare, feats, fit, load
    from supplement import arrays, train_hard
    from transfer_report import stored
    D = [r for r in load(RUN) if r["dataset"] == "dev_lo"]
    AD, sd = [arrays(r) for r in D], np.array([r["scene"] for r in D])
    w0 = np.array([json.loads((ROOT / "results/freeze.json").read_text(encoding="utf-8"))["config"]["weights"][n] for n in NAMES])
    par = {"V1": (w0, train_hard(AD)[0])}
    for s in np.unique(sd):
        tr = [AD[i] for i in np.flatnonzero(sd != s)]
        par[s] = (fit([a["X"] for a in tr], [a["ok"] for a in tr]), train_hard(tr)[0])
    res = {}
    for split, n in (("dev", 1331), ("v1", 1313)):
        R = [r for r in stored(split, n) if r["lo"]]
        sc = np.array([r["scene"] for r in R])
        sp, res[split] = np.array([space(x) for x in sc]), {}
        for s in SOURCES:
            H, hits, fake, differ = {k: [] for k in ("frozen", "support1", "svc1_support1", "hard1")}, [], [], 0
            for r in R:
                w, th = par["V1" if split == "v1" else r["scene"]]
                with np.load(ROOT / f"results/transfer/check_{split}/{r['id']}.npz") as z:
                    b1, ok, same = z[s + "_bij1"], z[s + "_ok1"], len(z[s + "_bij"]) == len(r[s + "_bij"]) and np.allclose(z[s + "_bij"], r[s + "_bij"], atol=1e-2, rtol=1e-3)
                    hits.append(z[s + "_hits"])
                    fake.append(z[s + "_fake"])
                assert same, f"{r['id']}: candidates differ from the stored run"
                differ += int((ok != r[s + "_ok1"]).any())
                ok, e = r[s + "_ok1"], r[s + "_e"]
                soft = np.where((v := e[:, 2] + e[:, 7] <= th).any(), v, True)
                svc = r[s + "_svc1"] if r[s + "_svc1"].any() else np.ones(len(ok), bool)
                H["frozen"].append(ok[(feats(r[s + "_bij"], e, NAMES) @ w).argmax()])
                H["support1"].append(ok[b1.argmax()])
                H["svc1_support1"].append(ok[np.where(svc, b1, -1).argmax()])
                H["hard1"].append(ok[np.where(soft, feats(b1, e, NAMES)[:, :2] @ w[:2], -np.inf).argmax()])
            H = {k: np.array(v, float) for k, v in H.items()}
            hits, fake = np.array(hits), np.array(fake)
            res[split][s] = {"recall_lo": {k: round(100 * v.mean(), 2) for k, v in H.items()},
                             "frozen_minus": {k: compare(H["frozen"], H[k], sc) | {"ci95_space": compare(H["frozen"], H[k], sp)["ci95_scene"]} for k in H if k != "frozen"},
                             "pairs_with_a_correct_pose_raw_384_72": np.round(100 * (hits > 0).mean(0), 2).tolist(), "same_for_a_decoy_pose": np.round(100 * (fake > 0).mean(0), 2).tolist(),
                             "median_correct_poses_when_any_raw": float(np.median(hits[hits[:, 0] > 0, 0])), "pairs_whose_flags_changed": differ}
    (ROOT / "results/transfer/check.json").write_text(json.dumps(res, indent=1, default=lambda v: v.item()), encoding="utf-8")
    print(json.dumps(res, indent=1, default=lambda v: v.item()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["collect", "report"])
    ap.add_argument("--split", choices=["dev", "V1"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    report() if a.what == "report" else collect(a.split, a.limit)
