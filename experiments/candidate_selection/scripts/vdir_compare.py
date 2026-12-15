"""Same-pool comparison with the viewpoint deviation score of SCVC. Rules: results/vdir/plan.md.

Usage (WSL): python scripts/vdir_compare.py collect --split dev|V1 [--limit N] [--out NAME]   |   python scripts/vdir_compare.py report
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

import transfer as t
from dense import Surface
from method import Residuals, normals, register, support
from vdir import vdir_terms

HERE = Path(__file__).resolve().parents[1]
SOURCES = ("own", "sc2", "ransac")
FILES = ["src/dense.py", "src/method.py", "src/vdir.py", "scripts/transfer.py", "scripts/vdir_compare.py", "results/freeze.json", "results/vdir/plan.md"]


def archive(split, k, name):
    """Stored support and correctness of the candidates of one pair."""
    p, v = (HERE / f"results/{'development' if split == 'dev' else 'v1'}/pairs/{k}.npz", "main") if name == "own" else (HERE / f"results/transfer/{split.lower()}/{k}.npz", name)
    with np.load(p) as z:
        return z[v + "_bij"], z[v + "_ok1"]


@torch.no_grad()
def collect(split, limit, name):
    out = HERE / f"results/vdir/{name or split.lower()}"
    out.mkdir(parents=True, exist_ok=True)
    sha = "\n".join(f"{hashlib.sha256((HERE / f).read_bytes()).hexdigest()}  {f}" for f in FILES) + "\n"
    rec = out.parent / f"{out.name}.sha256"
    assert not rec.exists() or rec.read_text() == sha, "code or plan changed since this run started"
    rec.write_text(sha)
    sc2, t0, n, ms, off = t.SC2(), time.time(), 0, [], 0
    for k, q, X, Y, meta, i in t.pairs(split, limit):
        n += 1
        dst = out / f"{k}.npz"
        if dst.exists():
            continue
        s, d = (torch.tensor(q[v], device=t.DEV) for v in ("kpts_src", "kpts_dst"))
        G, r = torch.tensor(np.asarray(q["trans_gt"]), dtype=torch.float64, device=t.DEV), {}
        near = lambda p, S: S.N[torch.cdist(p, S.S).argmin(1)]
        g = torch.Generator().manual_seed(i)
        A, B = (Surface(x, normals, n_max=t.FROZEN.n_surface, gen=g) for x in (X, Y))
        ns, nd = near(s, A), near(d, B)
        U, inv = torch.unique(d, dim=0, return_inverse=True)
        res = Residuals(s, d)
        for src, pool in (("own", None), ("sc2", sc2(s, d, i)[0]), ("ransac", t.ransac(s, d, i)[0])):
            if pool is not None:
                pool = pool[torch.isfinite(pool).all(2).all(1)].float()
                t.method.hypotheses = lambda *_: pool
            try:
                f = register(s, d, X, Y, t.FROZEN, seed=i, full=True)[1]
            finally:
                t.method.hypotheses = t.OWN
            torch.cuda.synchronize()
            c = time.perf_counter()
            v = vdir_terms(f["T1"], X, Y, s, ns, d, nd, normals)
            torch.cuda.synchronize()
            ms.append(1e3 * (time.perf_counter() - c))
            b, ok = archive(split, k, src)
            assert len(b) == len(v), f"{k} {src}: {len(v)} candidates, {len(b)} stored"
            gap = float(np.abs(b - f["bij"].cpu().numpy()).max())
            off += gap > 1e-2
            assert gap < 0.5, f"{k} {src}: support differs by {gap}"
            r |= {f"{src}_vdir": v.cpu().numpy(), f"{src}_bij": f["bij"].cpu().numpy(), f"{src}_bij1": support(res(f["T1"]), t.FROZEN.tau, inv, len(U)).cpu().numpy(), f"{src}_ok1": t.good(f["T1"], G), f"{src}_flags_changed": int((t.good(f["T1"], G) != ok).sum())}
        np.savez_compressed(dst, **meta, **r)
        torch.cuda.empty_cache()
        if limit or n % 100 == 0:
            print(n, round(time.time() - t0), "median ms per pool", round(float(np.median(ms)), 1), "support off by more than 0.01:", off, flush=True)
    print("DONE", n, round(time.time() - t0), flush=True)


def report():
    from make_split import space
    from pool_selection import NAMES, ROOT, RUN, compare, feats, fit, load
    from supplement import arrays, masked, train_hard

    def both(split, n):
        """Stored evidence of the frozen method joined with the deviation terms, per pair and source."""
        own, R = {r["id"]: r for r in load(RUN if split == "dev" else "v1")}, []
        for p in sorted((ROOT / f"results/vdir/{split}").glob("*.npz")):
            with np.load(p) as z, np.load(ROOT / f"results/transfer/{split}/{p.stem}.npz") as y:
                r = {"id": p.stem, "scene": own[p.stem]["scene"], "lo": str(own[p.stem]["dataset"]).endswith("lo"), "changed": 0}
                for s in SOURCES:
                    b, e, ok = (own[p.stem]["main_" + v] if s == "own" else y[f"{s}_{v}"] for v in ("bij", "e", "ok1"))
                    v = z[s + "_vdir"]
                    r["changed"] += int(z[s + "_flags_changed"] > 0)
                    L = np.stack([-np.log(np.maximum(v[:, 0], 1e-2)), np.log(np.maximum(v[:, 1], 0.5)), np.log(v[:, 2] + 0.02)], 1)
                    r[s] = {"X": feats(b, e, NAMES), "V": L[:, :2], "V3": L, "XV": np.concatenate([feats(b, e, NAMES), L[:, :1]], 1), "b": z[s + "_bij1"], "ok": ok, "v": v, "conflict": e[:, 2] + e[:, 7]}
            R.append(r)
        assert len(R) == n, f"{split}: {len(R)} of {n}"
        return R

    def pick(a, w):
        """Correctness of the choice of every rule on one pool."""
        v, ref = a["v"], int(a["b"].argmax())
        raw = v[:, 0] / (v[:, 1] + 1e-5) ** 2
        cost = lambda j: a["ok"][np.where(v[:, 2] < v[j, 2] / 5, 1e7, raw).argmin()]
        H, okh = masked(a, w["hard"][0])
        return {"frozen": a["ok"][(a["X"] @ w["X"]).argmax()], "vdir": cost(ref), "vdir_first": cost(0), "vdir_no_gate": a["ok"][raw.argmin()], "vdir_fit": a["ok"][(a["V"] @ w["V"]).argmax()], "vdir_fit3": a["ok"][(a["V3"] @ w["V3"]).argmax()], "hard": okh[(H @ w["hard"][1]).argmax()],
                "support": a["ok"][ref], "frozen_plus_deviation": a["ok"][(a["XV"] @ w["XV"]).argmax()], "pool": a["ok"].any()}

    D = both("dev", 1331)
    T = [r for r in D if r["lo"]]
    ts = np.array([space(r["scene"]) for r in T])
    frozen = np.array([json.loads((ROOT / "results/freeze.json").read_text(encoding="utf-8"))["config"]["weights"][n] for n in NAMES])
    HA = {r["id"]: arrays(r) for r in load(RUN) if r["dataset"] == "dev_lo"}

    def train(tr):
        return {m: fit([r["own"][m] for r in tr], [r["own"]["ok"] for r in tr]) for m in ("X", "V", "V3", "XV")} | {"hard": train_hard([HA[r["id"]] for r in tr])}

    par = {"V1": train(T) | {"X": frozen}} | {s: train([T[i] for i in np.flatnonzero(ts != s)]) for s in np.unique(ts)}
    res = {"weights_all_dev_lo": {m: par["V1"][m].tolist() for m in ("X", "V", "V3", "XV")}}
    for split, R in (("dev", D), ("v1", both("v1", 1313))):
        sc, lo = np.array([r["scene"] for r in R]), np.array([r["lo"] for r in R])
        sp, res[split] = np.array([space(x) for x in sc]), {"pools_whose_flags_changed": int(sum(r["changed"] for r in R))}
        for s in SOURCES:
            C = [pick(r[s], par["V1" if split == "v1" else space(r["scene"])]) for r in R]
            H = {k: np.array([c[k] for c in C], float) for k in C[0]}
            cmp = lambda a, b, m: compare(H[a][m], H[b][m], sc[m]) | {"ci95_space": compare(H[a][m], H[b][m], sp[m])["ci95_scene"]}
            res[split][s] = {"recall": {k: {"lo": round(100 * v[lo].mean(), 2), "hi": round(100 * v[~lo].mean(), 2)} for k, v in H.items()},
                             "lo_frozen_minus": {k: cmp("frozen", k, lo) for k in ("vdir", "vdir_first", "vdir_no_gate", "vdir_fit", "vdir_fit3", "hard", "support")}, "hi_frozen_minus": {k: cmp("frozen", k, ~lo) for k in ("vdir", "vdir_no_gate", "vdir_fit", "vdir_fit3")},
                             "lo_hard_minus_vdir_fit": cmp("hard", "vdir_fit", lo), "lo_frozen_plus_deviation_minus_frozen": cmp("frozen_plus_deviation", "frozen", lo)}
    won = lambda c: c["delta_pp"] >= 2 and min(c["ci95"][0], c["ci95_scene"][0], c["ci95_space"][0]) > 0
    res["reliably_better_on_v1"] = {s: {k: bool(won(c)) for k, c in res["v1"][s]["lo_frozen_minus"].items()} for s in SOURCES}
    (ROOT / "results/vdir/result.json").write_text(json.dumps(res, indent=1, default=lambda v: v.item()), encoding="utf-8")
    print("weights", res["weights_all_dev_lo"])
    print("reliably better on V1", res["reliably_better_on_v1"])
    for split in ("v1", "dev"):
        print("==", split, "flags changed", res[split]["pools_whose_flags_changed"])
        for s in SOURCES:
            print("--", s, *(f"\n   {k}: {v}" for k, v in res[split][s].items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["collect", "report"])
    ap.add_argument("--split", choices=["dev", "V1"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    report() if a.what == "report" else collect(a.split, a.limit, a.out)
