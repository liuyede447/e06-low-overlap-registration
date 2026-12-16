"""Our implementation of the SVC check on E06's stored refined pools and on 200 SC2-PCR hypotheses. Usage: svc_run.py <group> [every]
The check itself (move, inverse, view, blocked, test) is executed from the earlier V2 script, so both runs share one code path.
Rows: a_first/a = support+overlap order, then first pose passing (comparison A); ic, ded = inlier-count and deduplicated-support order on the same pool; b_first/b = published system."""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import sys
import time
from multiprocessing import get_context

import numpy as np
from scipy.spatial import cKDTree

from inputs import CX, OUT, W, Group, good, read, save

src = (CX / "common.py").read_text(encoding="utf-8-sig")
exec("def move(" + src.split("def move(")[1].split("def select(")[0])


def first(order, X, Y, vx, vy, T, seen):
    """Rank (from 1) and index of the first pose passing both directions; rank 0 and the first pose if none passes."""
    for r, j in enumerate(order):
        j = int(j)
        if j not in seen:
            seen[j] = bool(test(X, Y, vx, vy, T[j]))
        if seen[j]:
            return r + 1, j
    return 0, int(order[0])


def one(k):
    t0, v = time.time(), G.get(k)
    X, Y, s, d = (v[q].astype(float) for q in ("X", "Y", "s", "d"))
    z, vx, vy, r = v["z"], view(X), view(Y), {}
    count = lambda T: np.array([(np.linalg.norm(move(s, t) - d, axis=1) < 0.1).sum() for t in T])
    T, seen = z["T1"].astype(float), {}
    b, e = z["bij"], z["e"]
    so = W["lbij"] * np.log(b.clip(0.3)) + W["lov10"] * np.log(e[:, [1, 6]] + 0.02).sum(1)
    for n, q in (("a", so), ("ded", b), ("ic", count(T))):
        o = np.argsort(-q, kind="stable")
        rank, j = first(o, X, Y, vx, vy, T, seen)
        r |= {f"{n}_rank": rank, f"{n}_win": j, f"{n}_ok": bool(z["ok1"][j]), f"{n}_first_ok": bool(z["ok1"][o[0]])}
    t1 = time.time()
    H = read((CX / "sc2_200" if G.name == "v2" and OLD else OUT / f"sc2_200/{G.name}") / f"{k}.npz")["T"].astype(float)
    if len(H):
        ok = good(H, v["G"], v["sub"])
        o = np.argsort(-count(H), kind="stable")
        rank, j = first(o, X, Y, vx, vy, H, {})
        r |= dict(b_rank=rank, b_win=j, b_ok=bool(ok[j]), b_first_ok=bool(ok[o[0]]), b_pool=bool(ok.any()), b_pose=H[j], b_first_pose=H[o[0]])
    else:
        r |= dict(b_rank=-1, b_win=-1, b_ok=False, b_first_ok=False, b_pool=False, b_pose=np.full((4, 4), np.nan), b_first_pose=np.full((4, 4), np.nan))
    save(DST / f"{k}.npz", e06=v["e06"], pool=bool(z["ok1"].any()), cluster=v["cluster"], n_hyp=len(H), sec_a=t1 - t0, sec_b=time.time() - t1, **r)
    return time.time() - t0


OLD = "old" in sys.argv
G = Group(sys.argv[1])
DST = OUT / f"svc/{sys.argv[1]}"
if __name__ == "__main__":
    ids = G.ids()[:: int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 1]
    todo, t0 = [k for k in ids if not (DST / f"{k}.npz").exists()], time.time()
    with get_context("spawn").Pool(int(os.environ.get("PROCS", 5))) as pool:
        for i, sec in enumerate(pool.imap_unordered(one, todo)):
            if i % 100 == 0:
                print(G.name, i, round(sec, 2), round(time.time() - t0), flush=True)
    R = [read(DST / f"{k}.npz") for k in ids]
    print("DONE", G.name, len(R), {q: int(sum(int(r[q]) for r in R)) for q in ("e06", "pool", "ic_first_ok", "ic_ok", "ded_ok", "a_first_ok", "a_ok", "b_first_ok", "b_ok", "b_pool")}, "wall", round(time.time() - t0),
          "median s", round(float(np.median([r["sec_a"] for r in R])), 2), round(float(np.median([r["sec_b"] for r in R])), 2), "max", round(max(float(r["sec_a"] + r["sec_b"]) for r in R), 1), flush=True)
