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
fail = {r['id']: r for r in json.load(open('why.json')) if not r['two_stage_newbij']}
rows = []
for i, q in enumerate(iter_dev_fpfh("all", 5000, None)):
    if q["dataset"] != "dev_lo": continue
    k = q["pair_id"].split("/")[1]
    if k not in fail: continue
    with np.load(DATA / f"processed/dev_fpfh/{k}.npz") as z:
        X, Y = (torch.tensor(load_pth(DATA / "external/predator/data/indoor" / str(z[v])), device=DEV) for v in ("src", "tgt"))
    s, d = (torch.tensor(q[v], device=DEV) for v in ("kpts_src", "kpts_dst"))
    G = torch.tensor(q["trans_gt"], dtype=torch.float64, device=DEV)
    out, f = register(s, d, X, Y, big, seed=i, full=True)
    ok0 = bool(good(out[None], G)[0])
    g = torch.Generator().manual_seed(i)
    A, B = (Surface(x, normals, n_max=cfg.n_surface, gen=g) for x in (X, Y))
    res, (U, inv) = Residuals(s, d), torch.unique(d, dim=0, return_inverse=True)
    def terms(T, tol=0.1):
        b = support(res(T), cfg.tau, inv, len(U))
        e = torch.cat([torch.cat([evidence(x, A.S, A.N, B), evidence(inverse(x), B.S, B.N, A)], 1) for x in T.split(64)])
        F = features(b, e); return torch.stack([w * F[n] for n, w in cfg.weights.items()], 1), F["free"], F["ov10"], b
    def more(T): return torch.cat([refine(x, A.S, A.N, B, steps=20, gate=(0.2, 0.05)) for x in T.split(32)])
    s1 = terms(f["T1"])[0].sum(1); top = torch.topk(s1, min(32, len(s1))).indices
    R = more(f["T1"][top]); S, fr, ov, b = terms(R); j = int(S.sum(1).argmax())
    g1 = torch.cat([G[None].float(), more(G[None].float())]); SG, frG, ovG, bG = terms(g1); h = int(SG.sum(1).argmax())
    r, t_ = err(R[j][None], G)
    inl = lambda T: int((res(T[None])[0] < 0.1).sum())
    rows.append({"id": k, "scene": q["scene"], "pool": fail[k]["pool"], "diff": (SG[h] - S[j]).tolist(), "free": [float(frG[h]), float(fr[j])], "ov": [float(ovG[h]), float(ov[j])], "bij": [float(bG[h]), float(b[j])],
                 "rot": float(r[0]), "t": float(t_[0]), "gt_inl": inl(g1[h])})
    torch.cuda.empty_cache()
json.dump(rows, open("terms.json", "w"))
D = np.array([r["diff"] for r in rows]); tot = D.sum(1); lose = tot <= 0
print("fail", len(rows), "truth loses", lose.sum(), "| terms", list(cfg.weights))
print("median truth-minus-winner per term, losing pairs", np.median(D[lose], 0).round(2), "total", np.median(tot[lose]).round(2))
big = D[lose].argmin(1); print("largest deficit term", {n: int((big == i).sum()) for i, n in enumerate(cfg.weights)})
print("losing pairs where truth wins on dense terms only", int((D[lose][:, 1:].sum(1) > 0).sum()), "| on free only", int((D[lose][:, 2] > 0).sum()), "| on overlap only", int((D[lose][:, 1] > 0).sum()))
for n in ("free", "ov", "bij"): print(n, "truth / winner median", np.median([r[n] for r, l in zip(rows, lose) if l], 0).round(4))
rr = np.array([[r["rot"], r["t"], r["gt_inl"]] for r in rows])[lose]
near = (rr[:, 0] < 25) & (rr[:, 1] < 0.6); print("winner near-miss (<25deg,<0.6m)", int(near.sum()), "| median winner error", np.median(rr[:, :2], 0).round(2), "| truth inliers median", np.median(rr[:, 2]), "| truth inliers<10", int((rr[:, 2] < 10).sum()))
import collections; print(collections.Counter(r["scene"] for r, l in zip(rows, lose) if l))
