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
         "free": e[:, 2] + e[:, 7], "agree": e[:, 3] + e[:, 8], "back": e[:, 4] + e[:, 9], "maxfree": np.maximum(e[:, 2], e[:, 7]),
         "logfree": np.log(e[:, 2] + .003) + np.log(e[:, 7] + .003), "sqfree": np.sqrt(e[:, 2]) + np.sqrt(e[:, 7]), "satbij1": lg(np.minimum(b1, 15)) , "satbij1_8": lg(np.minimum(b1, 8)),
         "minov": np.log(np.minimum(e[:, 1], e[:, 6]) + .02), "freerel": np.log((e[:, 2] + .003) / (e[:, 2] + e[:, 3] + .03)) + np.log((e[:, 7] + .003) / (e[:, 7] + e[:, 8] + .03))}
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
sets = {"current": F0, "refined bij": ("lbij1","lov10","free"), "log free": ("lbij1","lov10","logfree"), "free+log free": ("lbij1","lov10","free","logfree"), "free+sqrt": ("lbij1","lov10","free","sqfree"),
 "relative free": ("lbij1","lov10","free","freerel"), "saturated bij 15": ("lbij1","satbij1","lov10","free"), "saturated bij 8": ("lbij1","satbij1_8","lov10","free"),
 "all": ("lbij","lbij1","satbij1","lov10","lov5","minov","free","logfree","sqfree","freerel","agree","back")}
for v, K in (("big", 200), ("big", 512), ("pivot6000", 512)):
    ref = loso(v, K, F0)
    print("##", v, K, "pool", p([R[i][v, "ok"][:K].any() for i in ids]))
    for n, F in sets.items():
        h = loso(v, K, F); nh = sc != "7-scenes-heads"
        print(f"{n:18s} {p(h)} vs current {cmp(h, ref)} | vs frozen72 {cmp(h, base)} | no heads {100*(h-ref)[nh].mean():+.2f}")
