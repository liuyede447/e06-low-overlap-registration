"""Development check of refine_out.py: stored V2 poses reproduced, and the KITTI surfaces give the stored evidence of the reference pose. Prints no baseline recall."""
import sys, time
import numpy as np, torch
from inputs import GT, OUT, Group, read
sys.path.insert(0, str(GT / "scripts"))
from dense import Surface, evidence, inverse
from method import normals
from signals import C, DEV
Z = [read(p) for p in (OUT / "refined/v2").glob("*.npz")]
print("v2 pairs", len(Z), "check median", np.median([z["check"] for z in Z]), "max", np.max([z["check"] for z in Z])) if Z else print("v2: no output")
g, w, t = Group("kitti"), [], time.time()
with torch.no_grad():
    for k in list(g.ids())[::170]:
        v = g.get(k); z = v["z"]
        X, Y = (torch.tensor(v[q], device=DEV) for q in ("X", "Y"))
        q = torch.Generator().manual_seed(v["seed"])
        A, D = (Surface(x, normals, n_max=C.n_surface, gen=q) for x in (X, Y))
        G = torch.tensor(v["G"], dtype=torch.float64, device=DEV).float()[None]
        e = torch.cat([evidence(Q, U.S[:C.n_eval], U.N[:C.n_eval], V) for Q, U, V in ((G, A, D), (inverse(G), D, A))], 1).cpu().numpy()[0]
        w.append(float(np.abs(e - z["truth_e"]).max()))
print("kitti", len(w), "check median", np.median(w), "max", np.max(w), "s/pair", round((time.time() - t) / len(w), 2))
