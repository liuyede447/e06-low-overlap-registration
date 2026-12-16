"""The interval code against numbers already in the manuscript, and every template filled for all three cases. No new result is read."""
import numpy as np
import report as r
from inputs import RA, V4, Group, read, GT
from kitti_report import arrays, good as kgood

g = Group("v4"); Z = [read(p) for p in g.items.values()]
print("V4 E06 - support, expected +18.45 [14.58, 22.21] 144:11", r.compare("v4", [z["ok"] for z in Z], [z["ok1"][z["bij"].argmax()] for z in Z], [str(z["scene"]) for z in Z]))
for kind, want in (("fpfh", "+5.41 [3.18, 7.61]"), ("fcgf", "+10.61 [7.77, 13.45]")):
    g = Group("lo_" + kind); ids = sorted(g.ids(), key=lambda k: k + ".npz"); Z = [read(g.items[k][2]) for k in ids]
    print(kind, "E06 - RegScorer, expected", want, r.compare("lo_" + kind, [z["ok"] for z in Z], [z["ok1"][z["reg"].argmax()] for z in Z], [f"{z['scene']}/{z['pair'][0]}" for z in Z]))
g = Group("kitti"); V = [(g.items[k], read(RA / f"results/kitti/check/{k}.npz")) for k in g.ids()]
ok = [kgood(z["err1"], i[0], False) for i, z in V]
print("KITTI E06 - support, compare with the stored report", r.compare("kitti", [o[int(z["best"])] for o, (i, z) in zip(ok, V)], [o[z["bij"].argmax()] for o, (i, z) in zip(ok, V)], [i[3] for i, z in V]))
T = r.sentences()
for q, G in r.MAIN.items():
    for case, d in (("lead", [1] * 6), ("zero", [1, 0, 1, 0, 0, 1]), ("behind", [-1, 0, 1, 1, 0, 1])):
        R = {k: dict(delta=3.21 * s + 0.1, lo=3 * s - 1 if s < 1 else 0.4, hi=-0.3 if s < 0 else 6.0, case={1: "lead", 0: "zero", -1: "behind"}[s]) for k, s in zip(G, d)}
        assert r.overall(R) == case
        s = r.fill(T[q, case], R); assert "@" not in s; print(q, case, "|", s[:400])
        if q != "B": s = r.fill(T["abstract " + q, case], R); assert "@" not in s; print("   abstract |", s)
