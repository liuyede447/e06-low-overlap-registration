"""The released SCVC registration on one group. Rules: plan.md.  Usage: scvc_run.py <group> [--every N] [--out DIR] [--repeats 3]
Groups: v4, v4hi, lo_fpfh, lo_fcgf (locked), used_fpfh, used_fcgf (development-used), kitti, kitti10.
V4 and KITTI: model = first cloud, scene = second cloud, pose used as returned (the authors' KITTI entry). 3DLoMatch: the authors' gt.log lists every
pair in the opposite order (gtlog.py), so model = our second cloud, scene = our first, and the pose is inverted. The reference pose only labels finished poses."""
import argparse
import io
import os
import re
import struct
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from inputs import DATA, OUT, RA, Group, good, read, save

EXE, TMP = Path.home() / "build/scvc/scvc_driver", Path.home() / "scvc_tmp"
FEAT = DATA / "external/scvc"
ENV = os.environ | {"OMP_NUM_THREADS": str(os.cpu_count())}
TIMEOUT = 600


def drive(*a):
    """Exit code of the driver; None after the time limit."""
    try:
        return subprocess.run([str(EXE), *map(str, a)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=ENV, timeout=TIMEOUT).returncode
    except subprocess.TimeoutExpired:
        return None


def with_normals(keys, dense, mode, dst=None):
    """Denoising (3DMatch settings only) and normals of the authors' code; the key points come first."""
    src, out = TMP / f"n{os.getpid()}.in", dst or TMP / f"n{os.getpid()}.out"
    with open(src, "wb") as h:
        h.write(struct.pack("ii", len(keys), len(dense)))
        h.write(np.ascontiguousarray(keys, np.float32).tobytes())
        h.write(np.ascontiguousarray(dense, np.float32).tobytes())
    part = out.with_suffix(".part")
    assert drive("normals", src, part, mode) == 0, "normals failed"
    part.replace(out)
    return load_normals(out)


def load_normals(p):
    b = p.read_bytes()
    return np.frombuffer(b, np.float32, offset=4).reshape(-1, 6)


@lru_cache(maxsize=None)
def draw(n):
    """The authors' samplepoint: 5,000 rows drawn with their seed."""
    return np.array(subprocess.run([str(EXE), "sample", str(n)], capture_output=True, text=True, check=True).stdout.split(), int) if n > 5000 else np.arange(n)


def inverted(P):
    Q = np.full_like(P, np.nan)
    ok = np.isfinite(P).all((1, 2))
    Q[ok] = np.linalg.inv(P[ok])
    return Q


class Source:
    """prepare(id) -> first and second cloud with normals, their key point features, pool in the units of the clouds, record of E06."""

    def __init__(self, name):
        self.name = name
        self.kitti = name.startswith("kitti")
        self.g = Group(name) if name != "kitti10" else None
        if name == "kitti10":
            from kitti import Kitti
            self.K = Kitti()
            self.keys = {f"10m_{n}": ("10m", f, n) for f, n in self.K.keys("10m")}
        elif self.kitti:
            self.K, self.keys = self.g.K, self.g.items
        self.ids = list(self.keys) if self.kitti else self.g.ids()

    # KITTI: FPFH on the stored 0.3 m key points, raw scans, metres and lidar axes
    def fpfh_kitti(self, p):
        import open3d as o3d
        c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p.astype(float)))
        S = o3d.geometry.KDTreeSearchParamHybrid
        c.estimate_normals(S(radius=0.6, max_nn=30))
        return np.asarray(o3d.pipelines.registration.compute_fpfh_feature(c, S(radius=1.5, max_nn=100)).data).T.astype(np.float32)

    def prepare_kitti(self, k):
        from kitti import AXES, SCALE, pcd
        sub, folder, num = self.keys[k][:3]
        R = []
        for v in ("src", "tgt"):
            q, raw = (pcd(self.K.z.read(f"{folder}/{num}/{n}.pcd")) for n in (f"{v}_kpts", f"raw_{v}"))
            f, j = self.fpfh_kitti(q), draw(len(q))
            R += [with_normals(q[j], raw, "kitti"), f[j]]
        if self.g:
            z = read(OUT / f"kitti_pool/{k}.npz")
            T = np.repeat(np.eye(4)[None], len(z["T1"]), 0)
            T[:, :3, :3], T[:, :3, 3] = AXES.T @ z["T1"][:, :3, :3].astype(float) @ AXES, z["T1"][:, :3, 3].astype(float) @ AXES * SCALE
            s = read(RA / f"results/kitti/check/{k}.npz")
            rec = dict(pool=T, bij=s["bij"], ok1=(s["err1"][:, 0] <= 5) & (6 * s["err1"][:, 1] <= {"lc1": 1.2, "lc2": 1.8}[sub]), e06=int(z["stored"]))
        else:
            rec = dict(pool=np.zeros((0, 4, 4)), bij=np.zeros(0), ok1=np.zeros(0, bool), e06=-1)
        G = np.loadtxt(io.BytesIO(self.K.z.read(f"{folder}/{num}/fpfh@gtmat.txt")))
        H = self.K.load((folder, num))[4]

        def native(P):
            Q = np.repeat(np.eye(4)[None], len(P), 0)
            Q[:, :3, :3], Q[:, :3, 3] = AXES @ P[:, :3, :3] @ AXES.T, P[:, :3, 3] @ AXES.T / SCALE
            return Q
        assert np.allclose(native(G[None])[0], H)
        return R, rec | dict(G=H, sub=sub, native=native)

    # V4: the FPFH of v4.py, recomputed and checked against the stored match rows
    @lru_cache(maxsize=12)
    def fpfh_v4(self, p):
        from extract_dev_fpfh import fpfh
        a, b = fpfh(np.load(p).astype(np.float64))
        return a.astype(np.float32), b

    def prepare_v4(self, k):
        from sklearn.neighbors import NearestNeighbors
        v = self.g.get(k)
        s, d, (pa, pb) = self.g.rows
        (A, fa), (B, fb) = self.fpfh_v4(str(pa)), self.fpfh_v4(str(pb))
        i = NearestNeighbors(n_neighbors=1).fit(fb).kneighbors(fa)[1][:, 0]
        assert np.array_equal(A, s) and np.array_equal(B[i], d), "recomputed matches differ from the stored rows"
        j = self.g.j
        return [with_normals(A[j], v["X"], "3dmatch"), fa[j], with_normals(B, v["Y"], "3dmatch"), fb], self.record(v["z"])

    # 3DLoMatch: the authors' key points and descriptors, raw fragments
    @lru_cache(maxsize=6)
    def fragment(self, kind, scene, i):
        p = next(q for q in (FEAT / kind).rglob(f"cloud_bin_{i}.ply_{kind.lower()}.txt") if q.parent.name == scene)
        cache = TMP / f"feat/{kind}_{scene}_{i}.npz"
        if not cache.exists():
            with open(p) as h:
                r, c = (int(float(x) + 1e-5) for x in h.readline().split())
                a = np.array(h.read().split(), np.float32).reshape(r, c + 3)
            save(cache, a=a)
        a, n = read(cache)["a"], TMP / f"feat/{kind}_{scene}_{i}.nrm"
        if not n.exists():
            b = self.g.half.m.read(f"3DLoMatch/all_fpfh/{scene}_3dlomatch/cloud_bin_{i}.ply")
            head, body = b.split(b"end_header\n", 1)
            m = int(re.search(rb"element vertex (\d+)", head)[1])
            assert head.count(b"property float") == 3 and len(body) == 12 * m
            with_normals(a[:, :3], np.frombuffer(body, np.float32).reshape(m, 3), "3dmatch", n)
        return load_normals(n), a[:, 3:]

    def prepare_lo(self, k):
        _, key, p = self.g.items[k]
        kind = self.name.split("_")[1].upper()
        r = self.record(read(p))
        return [x for i in key[:1:-1] for x in self.fragment(kind, key[1], i)], r | dict(pool=np.linalg.inv(r["pool"]), native=inverted)

    def record(self, z):
        return dict(pool=z["T1"].astype(float), bij=z["bij"], ok1=z["ok1"], e06=int(z["ok"]), G=z["truth"].astype(float), sub=None, native=lambda P: P)

    def prepare(self, k):
        return (self.prepare_kitti if self.kitti else self.prepare_v4 if self.name.startswith("v4") else self.prepare_lo)(k)


def run(src, k, repeats):
    t0 = time.time()
    (a, fa, b, fb), r = src.prepare(k)
    t1, pool = time.time(), r["pool"]
    job, out = TMP / f"j{os.getpid()}.in", TMP / f"j{os.getpid()}.out"
    with open(job, "wb") as h:
        h.write(struct.pack("8i", int(src.kitti), len(a), len(fa), len(b), len(fb), fa.shape[1], repeats, len(pool)))
        for x in (a, b, fa, fb):
            h.write(np.ascontiguousarray(x, np.float32).tobytes())
        h.write(np.ascontiguousarray(pool, np.float64).tobytes())
    out.unlink(missing_ok=True)
    codes, first = [], 0
    while first < repeats:  # a crash costs the repeat in which it happened
        c = drive("pair", job, out, first)
        n = out.stat().st_size // 8 if out.exists() else 0
        done = max(n - 2 * len(pool), 0) // 18
        codes.append(-999 if c is None else c)
        if c == 0:
            break
        if n < 2 * len(pool):  # crashed before the pool was scored: nothing more to gain from this pair
            break
        x = np.fromfile(out, np.float64, count=2 * len(pool) + 18 * done)
        x.tofile(out)  # drop a half-written record
        last = int(x[-18]) if done else -1
        first = max(last, first - 1) + 2
    x = np.fromfile(out, np.float64) if out.exists() else np.zeros(0)
    P, sec = np.full((repeats, 4, 4), np.nan), np.full(repeats, np.nan)
    ov, oc, win = np.full(len(pool), np.nan), np.full(len(pool), np.nan), -1
    if len(pool) and len(x) >= 2 * len(pool):
        ov, oc = x[:2 * len(pool)].reshape(-1, 2).T
        order = np.argsort(-r["bij"], kind="stable")  # the pose with most support takes the place of the cluster with most votes
        cost = np.where(ov < ov[order[0]] / 5, 1e7, oc)
        win = int(order[np.argsort(np.nan_to_num(cost[order], nan=np.inf), kind="stable")[0]])
    for q in x[2 * len(pool):].reshape(-1, 18):
        P[int(q[0])], sec[int(q[0])] = q[2:].reshape(4, 4), q[1]
    P = r["native"](P)
    save(DST / f"{k}.npz", pose=P, ok=good(P, r["G"], r["sub"]), sec=sec, codes=np.array(codes), overlap=ov, occlude=oc, win=win, win_ok=bool(win >= 0 and r["ok1"][win]), e06=r["e06"], prep_s=t1 - t0, total_s=time.time() - t0, n_keys=np.array([len(fa), len(fb)]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("group")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--out", default="scvc")
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    (TMP / "feat").mkdir(parents=True, exist_ok=True)
    src, DST, t0 = Source(a.group), OUT / a.out / a.group, time.time()
    ids = src.ids[::a.every]
    for i, k in enumerate(ids):
        if not (DST / f"{k}.npz").exists():
            run(src, k, a.repeats)
            if i % 50 == 0:
                print(a.group, i, round(time.time() - t0), flush=True)
    R = [read(DST / f"{k}.npz") for k in ids]
    ok = np.array([r["ok"] for r in R])
    print("DONE", a.group, len(R), "recall per repeat", (100 * ok.mean(0)).round(2), "pool scoring", round(100 * np.mean([r["win_ok"] for r in R]), 2), "stored E06 withheld", "failures", int((~np.isfinite([r["pose"] for r in R]).all((2, 3))).sum()),
          "non-zero exits", sum(bool(np.any(r["codes"] != 0)) for r in R), "median s: one registration", round(float(np.nanmedian([r["sec"] for r in R])), 2), "preparation", round(float(np.median([r["prep_s"] for r in R])), 2), "pair", round(float(np.median([r["total_s"] for r in R])), 2), flush=True)
