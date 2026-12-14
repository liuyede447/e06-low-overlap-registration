"""Official TEASER++ and the official basic Python version of MAC on the pairs used by the other baselines.
Plan: results/baselines_official/plan_mac_teaser.md.

Usage (WSL): python scripts/baselines_mac_teaser.py --split dev|V1 [--every K] [--limit N] [--seconds S] [--tag NAME]
             python scripts/baselines_mac_teaser.py --check     (agreement with the official demo script)
"""
import argparse
import contextlib
import ctypes
import importlib.util
import io
import json
import multiprocessing as mp
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "scripts"), str(HERE.parent / "2026-12-09_banditclique-reg/src/tools")]
DEMO = HERE.parents[1] / "05_code/third_party/MAC/Python_implement"
BUILD = Path.home() / "build/teaser"
NAMES = ["mac_basic", "mac_basic_unrefined", "teaser_pp"]  # the second one skips the correspondence refinement of the demo
KEYS = ["mac", "mac", "teaser"]


def select_cliques(n, i, j, w):
    """Maximal cliques of the graph, then for every node its heaviest clique (first one on ties), as in the official demo.

    The cliques are streamed to scripts/clique_select.cpp, because a Python list of all of them can exceed the memory."""
    import igraph

    W = np.zeros((n, n), np.float32)
    W[i, j] = W[j, i] = w
    with tempfile.NamedTemporaryFile(dir="/dev/shm", prefix="mac_", delete=False) as f:  # deleted by clique_select
        W.tofile(f)
    p = subprocess.Popen([str(BUILD / "clique_select"), str(n), f.name], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    t = time.perf_counter()
    igraph.Graph(n=n, edges=np.stack([i, j], 1)).maximal_cliques(min=3, file=f"/dev/fd/{p.stdin.fileno()}")
    out = p.communicate()[0].decode().splitlines()
    if p.returncode:
        raise RuntimeError(f"clique_select returned {p.returncode}")
    return [[int(v) for v in x.split()] for x in out[1:]], int(out[0]), time.perf_counter() - t


def teaser(src, dst, noise, seconds):
    lib = ctypes.CDLL(str(BUILD / "libteaser_driver.so"))
    lib.teaser_solve.argtypes = [ctypes.c_int, *[ctypes.POINTER(ctypes.c_double)] * 2, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    T = np.eye(4)
    a, b = (np.ascontiguousarray(x, np.float64) for x in (src, dst))
    p = lambda x: x.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    t = time.perf_counter()
    size = lib.teaser_solve(len(a), p(a), p(b), noise, seconds, 12, p(T))
    return T, size, time.perf_counter() - t


def serve(pipe, memory_gb):
    import resource

    resource.setrlimit(resource.RLIMIT_DATA, (int(memory_gb * 2**30),) * 2)
    work = {"cliques": select_cliques, "teaser": teaser}
    while True:
        try:
            name, args = pipe.recv()
        except EOFError:  # the parent has finished
            return
        try:
            out = ("ok", work[name](*args))
        except MemoryError:
            out = ("memory", None)
        except Exception as e:
            out = ("memory" if "memory" in str(e).lower() else f"error: {type(e).__name__}: {e}", None)
        pipe.send(out)


class Worker:
    """A process that is killed and restarted when a call exceeds the wall-clock limit or crashes."""

    def __init__(self, memory_gb=5.0):
        self.memory_gb = memory_gb
        self.start()

    def start(self):
        ctx = mp.get_context("spawn")
        self.pipe, far = ctx.Pipe()
        self.p = ctx.Process(target=serve, args=(far, self.memory_gb), daemon=True)
        self.p.start()
        far.close()

    def call(self, seconds, name, *args):
        self.pipe.send((name, args))
        try:
            if self.pipe.poll(seconds):
                return self.pipe.recv()
            status = "timeout"
        except EOFError:
            status = "crash"
        self.p.kill()
        self.p.join()
        self.start()
        return status, None


def load_demo():
    spec = importlib.util.spec_from_file_location("mac_demo", DEMO / "example.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def mac(demo, worker, s, d, seconds, thr=0.1):
    """The official demo, with the ground truth taken out of the acceptance of the refined pose (it is always accepted)."""
    n = len(s)
    tic = time.perf_counter()
    D = (((s[:, None] - s[None]) ** 2).sum(-1) ** 0.5 - ((d[:, None] - d[None]) ** 2).sum(-1) ** 0.5).abs()
    F = torch.clamp(1 - D**2 / thr**2, min=0)
    del D
    F.fill_diagonal_(0)
    F[F < 0.99] = 0
    S = torch.matmul(F, F) * F
    i, j = torch.triu(S, 1).nonzero(as_tuple=True)
    info = {"edges": len(i), "cliques": None, "search_s": None}
    status, out = worker.call(seconds, "cliques", n, i.cpu().numpy(), j.cpu().numpy(), S[i, j].cpu().numpy())
    info["status"] = status
    if status != "ok":
        info["total_s"] = round(time.perf_counter() - tic, 3)
        return None, None, info
    cliques, info["cliques"], info["search_s"] = out[0], out[1], round(out[2], 3)
    best, T = 0, None
    for k in sorted({len(c) for c in cliques}):
        for part in torch.tensor([c for c in cliques if len(c) == k], device=s.device).split(512):
            P = demo.rigid_transform_3d(s[part], d[part], None, 0)
            e = torch.norm(demo.transform(s[None], P) - d[None], dim=-1)
            score = ((thr - e) / thr * (e < thr)).sum(-1)
            if score.max() > best:
                best, T = score.max(), P[score.argmax()]
    if T is None:
        info["status"] = "no clique"
        info["total_s"] = round(time.perf_counter() - tic, 3)
        return None, None, info
    R = demo.post_refinement(T[None], s[None], d[None], 20)[0]
    info["total_s"] = round(time.perf_counter() - tic, 3)
    return T, R, info


def check():
    """Run the unmodified demo and this wrapper on the demo data and on a few development pairs, and compare the chosen cliques and the poses."""
    from collect import iter_dev_fpfh

    demo, worker = load_demo(), Worker()
    demo.visualization = lambda a, b, T: None
    fit, post, seen = demo.rigid_transform_3d, demo.post_refinement, {}

    def spy_fit(A, B, weights=None, weight_threshold=0):
        if weights is None:
            seen["cliques"].update(tuple(sorted(map(tuple, c))) for c in A.cpu().numpy().tolist())
        return fit(A, B, weights, weight_threshold)

    def spy_post(initial_trans, *args, **kw):
        seen["before"] = initial_trans[0].clone()
        seen["after"] = post(initial_trans, *args, **kw)[0]
        return seen["after"][None]

    demo.rigid_transform_3d, demo.post_refinement = spy_fit, spy_post
    x = np.loadtxt(DEMO / "test/corr_data.txt", dtype=np.float32)
    data = [("demo", x[:, :3], x[:, 3:6], np.loadtxt(DEMO / "test/GTmat.txt"))]
    data += [(q["pair_id"], q["kpts_src"], q["kpts_dst"], q["trans_gt"]) for i, q in enumerate(iter_dev_fpfh("all", 5000, 300)) if q["dataset"] == "dev_lo" and i % 12 == 0][:8]
    for name, s, d, gt in data:
        # one isolated correspondence: the demo stops when every node belongs to a clique
        s, d = np.vstack([s, [[1000, 0, 0]]]).astype(np.float32), np.vstack([d, [[0, 5000, 0]]]).astype(np.float32)
        runs = []
        with tempfile.TemporaryDirectory() as tmp:
            np.savetxt(f"{tmp}/corr_data.txt", np.hstack([s, d]), fmt="%.9g")
            np.savetxt(f"{tmp}/GTmat.txt", gt)
            for f in ("source.ply", "target.ply"):
                (Path(tmp) / f).symlink_to(DEMO / "test" / f)
            S, D = (torch.tensor(np.asarray(v, np.float32), device="cuda") for v in (s, d))
            for run in (lambda: demo.test(tmp), lambda: mac(demo, worker, S, D, 120)):
                seen.clear()
                seen["cliques"] = set()
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        run()
                except (IndexError, ValueError) as e:
                    print(name, "stopped:", type(e).__name__, e)
                runs.append(dict(seen))
        if all("after" in r for r in runs):
            gap = [float((runs[0][k] - runs[1][k]).abs().max()) for k in ("before", "after")]
            print(name, "cliques demo/ours/shared", len(runs[0]["cliques"]), len(runs[1]["cliques"]), len(runs[0]["cliques"] & runs[1]["cliques"]), "pose difference before/after refinement", gap, flush=True)
        status, out = worker.call(60, "teaser", s, d, 0.05, 30.0)
        print("   TEASER++", status, "clique", out[1], "seconds", round(out[2], 2), "largest difference from GT", round(float(np.abs(out[0] - gt).max()), 3), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "V1"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--tag")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        return check()
    from collect import DATA, DEV, good, iter_dev_fpfh, load_pth
    from dense import Surface, refine
    from method import Config, normals

    cfg = Config()

    def dev():
        for i, q in enumerate(iter_dev_fpfh("all", 5000, a.limit)):
            if i % a.every == 0:
                k = q["pair_id"].split("/")[1]
                yield k, q, DATA / f"processed/dev_fpfh/{k}.npz", DATA / "external/predator/data/indoor", {"scene": q["scene"], "dataset": q["dataset"]}, i

    def holdout():
        from holdout import read_pair, release

        assert (HERE / "results/v1/result.json").exists(), "the V1 judgement comes first"
        for p in release("V1")[1][: a.limit : a.every]:
            q, _, _, meta = read_pair(p)
            yield p.stem, q, p, DATA / "external/predator_holdout", meta, int(p.stem)

    out = HERE / f"results/baselines_official/mac_teaser_{a.tag or a.split.lower()}"
    out.mkdir(exist_ok=True)
    log = out / "rows.jsonl"
    rows = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    done = {str(r["id"]) for r in rows}
    demo, worker, t0 = load_demo(), Worker(), time.time()
    with log.open("a", encoding="utf-8") as f:
        for k, q, npz, root, meta, i in (dev() if a.split == "dev" else holdout()):
            if str(k) in done:
                continue
            s, d = (torch.tensor(q[v], dtype=torch.float32, device=DEV) for v in ("kpts_src", "kpts_dst"))
            G = torch.tensor(q["trans_gt"], dtype=torch.float64, device=DEV)
            with torch.no_grad():
                mac_raw, mac_T, mac_info = mac(demo, worker, s, d, a.seconds)
            tic = time.perf_counter()
            status, res = worker.call(a.seconds + 60, "teaser", q["kpts_src"], q["kpts_dst"], 0.05, a.seconds)
            tz_info = {"status": status if status != "ok" or res[1] else "invalid", "clique": res and res[1], "total_s": round(time.perf_counter() - tic, 3)}
            T = [mac_T, mac_raw, torch.tensor(res[0], dtype=torch.float32, device=DEV) if status == "ok" and res[1] else None]
            found = np.array([x is not None and bool(torch.isfinite(x).all()) for x in T])
            P = torch.stack([x if v else torch.eye(4, device=DEV) for x, v in zip(T, found)]).float()
            with np.load(npz) as z:
                X, Y = (torch.tensor(load_pth(root / str(z[v])), device=DEV) for v in ("src", "tgt"))
            g = torch.Generator().manual_seed(i)
            A, B = (Surface(x, normals, n_max=cfg.n_surface, gen=g) for x in (X, Y))
            with torch.no_grad():
                R = refine(P, A.S[: cfg.n_probe], A.N[: cfg.n_probe], B, steps=cfg.dense_steps)
            rows.append({"id": k, **meta, "raw": (good(P, G) & found).astype(int).tolist(), "refined": (good(R, G) & found).astype(int).tolist(), "found": found.astype(int).tolist(), "mac": mac_info, "teaser": tz_info})
            f.write(json.dumps(rows[-1]) + "\n")
            f.flush()
            if len(rows) % 20 == 0:
                print(len(rows), round(time.time() - t0), flush=True)
    res = {"n": {}, "seconds_limit": a.seconds, "methods": {}}
    for b in sorted({r["dataset"] for r in rows}):
        sub = [r for r in rows if r["dataset"] == b]
        res["n"][b] = len(sub)
        for m, name in enumerate(NAMES):
            key = KEYS[m]
            st = [r[key]["status"] for r in sub]
            ts = [r[key]["total_s"] for r in sub if "total_s" in r[key]]
            ok = [r for r in sub if r["found"][m]]
            res["methods"].setdefault(name, {})[b] = {
                **{v: round(100 * float(np.mean([r[v][m] for r in sub])), 2) for v in ("raw", "refined")},
                "refined_if_found": round(100 * float(np.mean([r["refined"][m] for r in ok])), 2) if ok else None,
                "status": {x: st.count(x) for x in sorted(set(st))},
                "seconds_median_p90_max": [round(float(np.quantile(ts, v)), 2) for v in (0.5, 0.9, 1)] if ts else None}
    (out / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
