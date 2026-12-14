"""For dev_lo pairs the 512-candidate version fails: does the score prefer the aligned true pose, and can longer refinement reach it?"""
import json, sys
from dataclasses import replace
from pathlib import Path
import numpy as np, torch
sys.dont_write_bytecode = True
HERE = Path("./research/06_experiments/2026-12-10_candidate-funnel")
sys.path.insert(0, str(HERE / "scripts"))
from collect import DATA, DEV, good, iter_dev_fpfh, load_pth
from dense import Surface, evidence, inverse, refine
from method import Config, Residuals, features, normals, register, support
cfg = Config(**json.loads((HERE / "results/freeze.json").read_text(encoding="utf-8"))["config"])
big = replace(cfg, n_distinct=2000, n_dense=512, n_eval=1024)
def err(T, G):
    T = T.double(); c = 0.5 * (torch.einsum("bij,ij->b", T[:, :3, :3], G[:3, :3]) - 1)
    return torch.rad2deg(torch.arccos(c.clamp(-1, 1))), (T[:, :3, 3] - G[:3, 3]).norm(dim=1)
rows = []
for i, q in enumerate(iter_dev_fpfh("all", 5000, None)):
    if q["dataset"] != "dev_lo": continue
    k = q["pair_id"].split("/")[1]
    with np.load(DATA / f"processed/dev_fpfh/{k}.npz") as z:
        X, Y = (torch.tensor(load_pth(DATA / "external/predator/data/indoor" / str(z[v])), device=DEV) for v in ("src", "tgt"))
    s, d = (torch.tensor(q[v], device=DEV) for v in ("kpts_src", "kpts_dst"))
    G = torch.tensor(q["trans_gt"], dtype=torch.float64, device=DEV)
    out, f = register(s, d, X, Y, big, seed=i, full=True)
    ok0 = bool(good(out[None], G)[0])
    g = torch.Generator().manual_seed(i)
    A, B = (Surface(x, normals, n_max=cfg.n_surface, gen=g) for x in (X, Y))
    res, (U, inv) = Residuals(s, d), torch.unique(d, dim=0, return_inverse=True)
    def score(T, b=None):
        b = support(res(T), cfg.tau, inv, len(U)) if b is None else b
        e = torch.cat([torch.cat([evidence(x, A.S, A.N, B), evidence(inverse(x), B.S, B.N, A)], 1) for x in T.split(64)])
        F = features(b, e); return sum(w * F[n] for n, w in cfg.weights.items())
    P, nP = A.S, A.N
    def more(T): return torch.cat([refine(x, P, nP, B, steps=20, gate=(0.2, 0.05)) for x in T.split(32)])
    # two-stage selection: the 32 best get 20 more steps on all points, then are scored again
    s1 = score(f["T1"], f["bij"])
    top = torch.topk(s1, min(32, len(s1))).indices
    R = more(f["T1"][top]); sr, sr_b = score(R, f["bij"][top]), score(R)
    okr = good(R, G)
    gt = more(G[None].float())
    row = {"id": k, "scene": q["scene"], "big": ok0, "pool": bool(good(f["T1"], G).any()), "big4096": bool(good(f["T1"][s1.argmax()][None], G)[0]),
           "two_stage": bool(okr[int(sr.argmax())]), "two_stage_newbij": bool(okr[int(sr_b.argmax())]),
           "top32": bool(good(f["T1"][top], G).any()), "top5": bool(good(f["T1"][torch.topk(s1, min(5, len(s1))).indices], G).any()),
           "gt_wins": float(score(gt)[0]) > float(sr_b.max()) and not bool(okr[int(sr_b.argmax())]), "gt_good": bool(good(gt, G)[0])}
    r, t = err(f["T1"], G); m = torch.tensor(good(f["T1"], G), device=DEV)
    if m.any():
        j = int(torch.where(m, s1, -1e9).argmax()); row |= {"ok_rank": int((s1 > s1[j]).sum()), "ok_rot": float(r[j]), "ok_t": float(t[j])}
    rows.append(row); torch.cuda.empty_cache()
json.dump(rows, open("why.json", "w"))
S = np.array([r["scene"] for r in rows]); rng = np.random.default_rng(2026); n = len(rows); BI = rng.integers(0, n, (10000, n))
v = {k: np.array([r[k] for r in rows], float) for k in ("big", "big4096", "two_stage", "two_stage_newbij", "pool", "top32", "top5", "gt_wins", "gt_good")}
print("n", n, {k: round(100 * x.mean(), 2) for k, x in v.items()})
for k in ("big4096", "two_stage", "two_stage_newbij"):
    dd = v[k] - v["big"]; b = 100 * dd[BI].mean(1); print(k, "- big", round(100 * dd.mean(), 2), np.percentile(b, [2.5, 97.5]).round(2), int((dd > 0).sum()), int((dd < 0).sum()))
F = [r for r in rows if not r["two_stage_newbij"]]
for nm, L in (("pool yes", [r for r in F if r["pool"]]), ("pool no", [r for r in F if not r["pool"]])):
    print("fail,", nm, len(L), "aligned truth would win", sum(r["gt_wins"] for r in L), "truth refine stays good", sum(r["gt_good"] for r in L))
L = [r for r in rows if r["pool"] and not r["big"]]; W = [r for r in rows if r["big"]]
for nm, Q in (("best correct candidate, not selected", L), ("selected correct", W)):
    print(nm, len(Q), "median rot/t/rank", *[round(float(np.median([r[k] for r in Q])), 3) for k in ("ok_rot", "ok_t", "ok_rank")])
