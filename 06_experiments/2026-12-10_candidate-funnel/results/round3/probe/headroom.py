"""Exploratory headroom probe on dev_lo only. Reads the project, writes only next to this file."""
import json, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np, torch
sys.dont_write_bytecode = True
HERE = Path("./research/06_experiments/2026-12-10_candidate-funnel")
sys.path.insert(0, str(HERE / "scripts"))
from collect import DATA, DEV, good, iter_dev_fpfh, load_pth
from method import Config, Residuals, hypotheses, register, support
OUT = Path(sys.argv[1]); LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
cfg = Config(**json.loads((HERE / "results/freeze.json").read_text(encoding="utf-8"))["config"])
big = replace(cfg, n_distinct=2000, n_dense=512, n_eval=1024)
V = {"base": cfg, "base1024": replace(cfg, n_eval=1024), "mid": replace(cfg, n_distinct=768, n_dense=200, n_eval=1024), "big": big,
     "pivot6000": replace(big, num_pivot=6000), "tau030": replace(big, tau_len=0.03), "tau006": replace(big, tau_len=0.006)}
rec, n, t0 = {}, 0, time.time()
for i, q in enumerate(iter_dev_fpfh("all", 5000, None)):
    if q["dataset"] != "dev_lo": continue
    if LIMIT and n >= LIMIT: break
    k = q["pair_id"].split("/")[1]
    with np.load(DATA / f"processed/dev_fpfh/{k}.npz") as z:
        X, Y = (torch.tensor(load_pth(DATA / "external/predator/data/indoor" / str(z[v])), device=DEV) for v in ("src", "tgt"))
    s, d = (torch.tensor(q[v], device=DEV) for v in ("kpts_src", "kpts_dst"))
    G = torch.tensor(q["trans_gt"], dtype=torch.float64, device=DEV)
    inl = int(((s @ G[:3, :3].float().T + G[:3, 3].float() - d).norm(dim=1) < 0.1).sum())
    res, (U, inv) = Residuals(s, d), torch.unique(d, dim=0, return_inverse=True)
    rec[f"{k}/meta"] = np.array([q["scene"], str(inl), str(len(s))])
    for name, c in V.items():
        torch.cuda.synchronize(); a = time.perf_counter()
        _, f = register(s, d, X, Y, c, seed=i, full=True)
        torch.cuda.synchronize(); ms = 1e3 * (time.perf_counter() - a)
        rec[f"{k}/{name}/ms"] = ms
        rec[f"{k}/{name}/ok"] = good(f["T1"], G)
        rec[f"{k}/{name}/bij"] = f["bij"].cpu().numpy()
        rec[f"{k}/{name}/bij1"] = support(res(f["T1"]), c.tau, inv, len(U)).cpu().numpy()
        rec[f"{k}/{name}/e"] = f["e"].cpu().numpy()
        if name in ("big", "pivot6000", "tau030", "tau006"):
            T = hypotheses(s, d, c)
            R = torch.cat([res.irls(x, c.tau, c.irls_steps) for x in T.split(1000)])
            rec[f"{k}/{name}/raw"] = np.array([good(T, G).any(), good(R, G).any()])
        del f
    torch.cuda.empty_cache()
    n += 1
    if n % 50 == 0: print(n, round(time.time() - t0), flush=True)
np.savez_compressed(OUT, **rec)
print("DONE", n, round(time.time() - t0), flush=True)
