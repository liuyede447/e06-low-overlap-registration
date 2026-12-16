"""The five-step dense refinement every other baseline receives, applied to the returned poses of comparisons B (SVC) and C (SCVC, repeats 1-3).
Same surfaces and seeds as the stored runs; the stored refined baseline poses (indoor) or the stored evidence of the reference pose (KITTI) verify them.
Usage: refine_out.py <group>"""
import sys
import time

import numpy as np
import torch

from inputs import GT, OUT, Group, good, read, save

sys.path.insert(0, str(GT / "scripts"))
from dense import Surface, evidence, inverse
from gt_refine import refined
from method import normals
from signals import C, DEV

name = sys.argv[1]
g, t0, worst = Group(name), time.time(), []
with torch.no_grad():
    for i, k in enumerate(g.ids()):
        p = OUT / f"refined/{name}/{k}.npz"
        if p.exists():
            worst.append(float(read(p)["check"]))
            continue
        v = g.get(k)
        z, f = v["z"], OUT / f"scvc/{name}/{k}.npz"
        B = read(OUT / f"svc/{name}/{k}.npz")["b_pose"][None]
        S = read(f)["pose"] if f.exists() else np.zeros((0, 4, 4))
        known = z["native_pose"].astype(float) if "native_pose" in z else np.zeros((0, 4, 4))
        X, Y = (torch.tensor(v[q], device=DEV) for q in ("X", "Y"))
        R = refined(np.concatenate([B, S, known]), X, Y, v["seed"])
        if len(known):
            check = float(np.abs(R[1 + len(S):] - z["native_refined_pose"]).max())
        else:
            q = torch.Generator().manual_seed(v["seed"])
            A, D = (Surface(x, normals, n_max=C.n_surface, gen=q) for x in (X, Y))
            G = torch.tensor(v["G"], dtype=torch.float64, device=DEV).float()[None]
            e = torch.cat([evidence(Q, U.S[:C.n_eval], U.N[:C.n_eval], V) for Q, U, V in ((G, A, D), (inverse(G), D, A))], 1).cpu().numpy()[0]
            check = float(np.abs(e - z["truth_e"]).max())
        worst.append(check)
        save(p, b_pose=R[0], b_ok=good(R[:1], v["G"], v["sub"])[0], s_pose=R[1:1 + len(S)], s_ok=good(R[1:1 + len(S)], v["G"], v["sub"]), check=check)
        torch.cuda.empty_cache()
        if i % 200 == 0:
            print(name, i, round(time.time() - t0), flush=True)
print("DONE", name, len(worst), "surface check: median", np.median(worst), "largest", np.max(worst), "above 1e-3:", int((np.array(worst) > 1e-3).sum()), flush=True)
