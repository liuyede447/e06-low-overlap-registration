"""SVC on KITTI with the visibility check on the raw clouds of the archive instead of the 0.3 m grid (addendum_kitti_raw.md).
Candidates, their order, the success labels, the tolerance 0.6 m, the direction threshold 0.99997 and the 2% limit are those of svc_run.py.
Usage: svc_raw.py kitti | kitti10 [every]      environment: PROCS"""
import os
import sys
import time
from multiprocessing import get_context

if __name__ == "__main__":  # worker processes inherit the choice
    os.environ["SVC_RAW"], EVERY = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1
WHICH, GRID = os.environ["SVC_RAW"], "GRID" in os.environ  # GRID=1: the 0.3 m grid, only for the 10 m check
sys.argv = [sys.argv[0], "kitti"]
import svc_run as S  # one thread per process, the check itself, first()
import numpy as np

from inputs import OUT, W, good, read, save
from kitti10 import Ten

G = S.G if WHICH == "kitti" else Ten()
DST, HYP = OUT / f"svc_raw/{WHICH}{'_grid' if GRID else ''}", OUT / ("sc2_200/kitti" if WHICH == "kitti" else "svc_raw/sc2_200/kitti10")


def raw(k):
    key = G.items[k][1:3] if WHICH == "kitti" else G.items[k]
    X, Y = G.K.load(key, True)[2:4]
    return [x[np.isfinite(x).all(1) & (np.linalg.norm(x, axis=1) > 1e-6)].astype(float) for x in (X, Y)]


def one(k):
    t0, v = time.time(), G.get(k)
    X, Y = (v[q].astype(float) for q in ("X", "Y")) if GRID else raw(k)
    s, d, vx, vy, r = v["s"].astype(float), v["d"].astype(float), S.view(X), S.view(Y), {}
    count = lambda T: np.array([(np.linalg.norm(S.move(s, t) - d, axis=1) < 0.1).sum() for t in T])
    if WHICH == "kitti":
        z = v["z"]
        T, seen, b, e = z["T1"].astype(float), {}, z["bij"], z["e"]
        so = W["lbij"] * np.log(b.clip(0.3)) + W["lov10"] * np.log(e[:, [1, 6]] + 0.02).sum(1)
        for n, q in (("a", so), ("ded", b), ("ic", count(T))):
            o = np.argsort(-q, kind="stable")
            rank, j = S.first(o, X, Y, vx, vy, T, seen)
            r |= {f"{n}_rank": rank, f"{n}_win": j, f"{n}_ok": bool(z["ok1"][j]), f"{n}_first_ok": bool(z["ok1"][o[0]])}
        r |= dict(e06=v["e06"], cluster=v["cluster"], pool=bool(z["ok1"].any()))
    t1, H = time.time(), read(HYP / f"{k}.npz")["T"].astype(float)
    if len(H):
        ok, o = good(H, v["G"], v["sub"]), np.argsort(-count(H), kind="stable")
        rank, j = S.first(o, X, Y, vx, vy, H, {})
        r |= dict(b_rank=rank, b_win=j, b_ok=bool(ok[j]), b_first_ok=bool(ok[o[0]]), b_pool=bool(ok.any()), b_pose=H[j])
    else:
        r |= dict(b_rank=-1, b_win=-1, b_ok=False, b_first_ok=False, b_pool=False, b_pose=np.full((4, 4), np.nan))
    save(DST / f"{k}.npz", truth_passes=bool(S.test(X, Y, vx, vy, v["G"])), points=[len(X), len(Y)], sec_a=t1 - t0, sec_b=time.time() - t1, **r)
    return time.time() - t0


if __name__ == "__main__":
    ids = G.ids()[::EVERY]
    todo, t0 = [k for k in ids if not (DST / f"{k}.npz").exists()], time.time()
    with get_context("spawn").Pool(int(os.environ.get("PROCS", 5))) as pool:
        for i, sec in enumerate(pool.imap_unordered(one, todo)):
            if i % 50 == 0:
                print(WHICH, i, round(sec, 1), round(time.time() - t0), flush=True)
    R = [read(DST / f"{k}.npz") for k in ids]
    c = lambda q: int(sum(int(r[q]) for r in R if q in r))
    t = np.array([r["sec_a"] + r["sec_b"] for r in R])
    print("DONE", WHICH, len(R), {q: c(q) for q in ("truth_passes", "b_first_ok", "b_ok", "b_pool") + (("e06", "a_first_ok", "a_ok", "ic_ok", "ded_ok") if WHICH == "kitti" else ())},
          "none passed (B)", sum(int(r["b_rank"]) == 0 for r in R), "wall", round(time.time() - t0), "median s", round(float(np.median(t)), 1), "max", round(float(t.max()), 1), flush=True)
