import sys, json
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
H = Path("./research/06_experiments/2026-12-10_candidate-funnel")
sys.path.insert(0, str(H / "scripts"))
from score_design import fit
W0 = json.loads((H / "results/freeze.json").read_text(encoding="utf-8"))["config"]["weights"]
z = np.load(sys.argv[1]); R = {}
for k in z.files:
    a = k.split("/"); r = R.setdefault(a[0], {})
    if a[1] == "meta": r["meta"] = z[k]
    else: r[(a[1], a[2])] = z[k]
ids = list(R); sc = np.array([R[i]["meta"][0] for i in ids]); inl = np.array([int(R[i]["meta"][1]) for i in ids])
names = [v for v in ("base", "base1024", "mid", "big", "pivot6000", "tau030", "tau006")]
def X(r, v, K, F):
    b, b1, e = r[v, "bij"][:K], r[v, "bij1"][:K], r[v, "e"][:K]
    lg = lambda x: np.log(np.maximum(x, 0.3))
    S = {"lbij": lg(b) - lg(b).max(), "lbij1": lg(b1) - lg(b1).max(), "lov10": np.log(e[:, 1] + .02) + np.log(e[:, 6] + .02), "lov5": np.log(e[:, 0] + .02) + np.log(e[:, 5] + .02),
         "free": e[:, 2] + e[:, 7], "agree": e[:, 3] + e[:, 8], "back": e[:, 4] + e[:, 9], "maxfree": np.maximum(e[:, 2], e[:, 7])}
    return np.stack([S[f] for f in F], 1)
F0 = ("lbij", "lov10", "free"); w0 = np.array([W0[f] for f in F0])
def frozen(v, K): return np.array([bool(R[i][v, "ok"][:K][(X(R[i], v, K, F0) @ w0).argmax()]) for i in ids], float)
def loso(v, K, F):
    C = [(X(R[i], v, K, F), R[i][v, "ok"][:K]) for i in ids]; h = np.zeros(len(ids))
    for s in np.unique(sc):
        w = fit(*zip(*[C[j] for j in np.flatnonzero(sc != s)]))
        for j in np.flatnonzero(sc == s): h[j] = C[j][1][(C[j][0] @ w).argmax()]
    return h
rng = np.random.default_rng(2026); B = rng.integers(0, len(ids), (10000, len(ids)))
def cmp(a, b):
    d = a - b; m = 100 * d[B].mean(1)
    return f"{100*d.mean():+.2f} [{np.percentile(m,2.5):.2f},{np.percentile(m,97.5):.2f}] +{int((d>0).sum())}/-{int((d<0).sum())}"
base = frozen("base", 72); p = lambda x: f"{100*np.mean(x):.2f}"
print("n", len(ids), "base", p(base))
print("-- raw ceiling (coarse / irls)")
for v in ("big", "pivot6000", "tau030", "tau006"): print(v, p([R[i][v, "raw"][0] for i in ids]), p([R[i][v, "raw"][1] for i in ids]))
u = lambda vs: np.array([any(R[i][v, "raw"][1] for v in vs) for i in ids])
print("union all", p(u(("big", "pivot6000", "tau030", "tau006"))))
print("-- variant K pool frozen loso ms | loso vs base")
for v in names:
    for K in ((72,) if v.startswith("base") else (72, 200) if v == "mid" else (72, 128, 200, 328, 512)):
        pool = [R[i][v, "ok"][:K].any() for i in ids]; l = loso(v, K, F0)
        print(v, K, p(pool), p(frozen(v, K)), p(l), f"{np.mean([float(R[i][v,'ms']) for i in ids[20:]]):.1f}", "|", cmp(l, base))
print("-- features, loso")
ref = {K: loso("big", K, F0) for K in (200, 512)}
for F in (F0 + ("lbij1",), ("lbij1", "lov10", "free"), F0 + ("agree",), F0 + ("back",), F0 + ("lov5",), F0 + ("maxfree",), F0 + ("lbij1", "lov5", "agree", "back", "maxfree")):
    print("+".join(F), *[f"K{K} {p(h)} vs F0 {cmp(h, ref[K])}" for K in (200, 512) for h in [loso("big", K, F)]])
print("-- by true inliers: n, raw ceiling(big), pool512, base, loso512")
for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 40), (40, 80), (80, 9999)):
    m = (inl >= lo) & (inl < hi)
    if m.any(): print(f"{lo}-{hi}", m.sum(), p(np.array([R[i]["big", "raw"][1] for i in ids])[m]), p(np.array([R[i]["big", "ok"].any() for i in ids])[m]), p(base[m]), p(ref[512][m]))
print("-- by scene: n, base, loso big200, loso big512, pool512")
for s in np.unique(sc):
    m = sc == s; print(s, m.sum(), p(base[m]), p(ref[200][m]), p(ref[512][m]), p(np.array([R[i]["big", "ok"].any() for i in ids])[m]))
