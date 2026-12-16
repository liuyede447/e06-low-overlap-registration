"""Why our KITTI 10 m recall is below the published one, and whether it matters for comparison B: the official SC2-PCR pipeline ends with post_refinement on all matches.
Applies that official step to the poses chosen by the SVC check. Diagnostic; overwrites nothing. Output: results/post_refine.json"""
import json
import sys

import numpy as np
import torch

from inputs import GROUPS, GT, OUT, Group, good, read
from baselines_official import official
from kitti10 import Ten
sys.path.insert(0, str(GT / "scripts"))
from gt_refine import refined

net = {u: official("SC2-PCR", c) for u, c in ((6.0, "config_KITTI.json"), (1.0, "config_3DMatch.json"))}


def post(P, s, d, u):
    if not np.isfinite(P).all():
        return P
    T = torch.tensor(P, dtype=torch.float32, device="cuda")[None].clone()
    T[:, :3, 3] *= u
    a, b = (torch.tensor(q * np.float32(u), device="cuda")[None] for q in (s, d))
    R = net[u].post_refinement(T, a, b, 20)[0].cpu().numpy().astype(float)
    R[:3, 3] /= u
    return R


def errors(T, G):
    c = ((T[:3, :3] * G[:3, :3]).sum() - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1)))), float(6 * np.linalg.norm(T[:3, 3] - G[:3, 3]))


out = {}
with torch.no_grad():
    g, R, E = Ten(), {}, []
    for k in g.ids():
        v, H = g.get(k), read(OUT / f"svc_raw/sc2_200/kitti10/{k}.npz")["T"].astype(float)
        n = np.array([(np.linalg.norm(v["s"] @ t[:3, :3].T + t[:3, 3] - v["d"], axis=1) < 0.1).sum() for t in H])
        ic, sv = H[np.argsort(-n, kind="stable")[0]], read(OUT / f"svc_raw/kitti10/{k}.npz")["b_pose"]
        s, d = (torch.tensor(v[q] * np.float32(6), device="cuda")[None] for q in ("s", "d"))
        full = net[6.0].SC2_PCR(s, d)[0].cpu().numpy().astype(float)  # unchanged official pipeline and settings
        full[:3, 3] /= 6
        P = {"200 hypotheses, inlier count": ic, "+ official re-estimation": post(ic, v["s"], v["d"], 6.0), "200 hypotheses, SVC check": sv, "SVC + official re-estimation": post(sv, v["s"], v["d"], 6.0),
             "SVC + our dense refinement": refined(sv[None], torch.tensor(v["X"], device="cuda"), torch.tensor(v["Y"], device="cuda"), v["seed"])[0], "full official SC2-PCR": full}
        for q, T in P.items():
            R.setdefault(q, []).append(bool(good(T[None], v["G"], "10m")[0]))
        if not R["200 hypotheses, inlier count"][-1]:
            E.append((k, len(H), *[round(x, 2) for q in ("200 hypotheses, inlier count", "+ official re-estimation") for x in errors(P[q], v["G"])]))
    out["kitti10"] = {q: [int(sum(v)), round(100 * float(np.mean(v)), 2)] for q, v in R.items()}
    print("kitti10", len(g.ids()), out["kitti10"], "\nfailures of the plain hypothesis: pair, hypotheses, deg, m, deg and m after re-estimation\n", *E, sep="\n", flush=True)
    for name in GROUPS:
        g, ok, old = Group(name), [], {"raw": [], "dense": []}
        for k in g.ids():
            v, r = g.get(k, pool=False) if name == "kitti" else g.get(k), read(OUT / f"svc/{name}/{k}.npz")
            ok.append(bool(good(post(r["b_pose"], v["s"], v["d"], 6.0 if name == "kitti" else 1.0)[None], v["G"], v["sub"])[0]))
            old["raw"].append(bool(r["b_ok"]))
            old["dense"].append(bool(read(OUT / f"refined/{name}/{k}.npz")["b_ok"]))
        out[name] = {"raw": round(100 * float(np.mean(old["raw"])), 2), "official re-estimation": round(100 * float(np.mean(ok)), 2), "dense refinement": round(100 * float(np.mean(old["dense"])), 2)}
        print(name, out[name], flush=True)
(OUT / "post_refine.json").write_text(json.dumps(out, indent=1))
