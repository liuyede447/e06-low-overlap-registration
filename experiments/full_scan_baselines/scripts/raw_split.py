"""KITTI comparison A on raw clouds, split by whether the reference pose passes the SVC check. Description only; the split uses the reference. Intervals as in recheck.py."""
import numpy as np
from recheck import R, interval, load
Z = [load(p) for p in sorted((R / "svc_raw/kitti").glob("*.npz"))]
t = np.array([bool(z["truth_passes"]) for z in Z])
c = np.array([str(z["cluster"]) for z in Z])
d = np.array([100.0 * (int(z["e06"]) - int(z["a_ok"])) for z in Z])
for n, m in (("reference passes", t), ("reference fails", ~t), ("without group 107", c != "107")):
    (lo, hi), u = interval(d[m], c[m])
    print(f"{n}: n={m.sum()} groups={u} E06-A {d[m].mean():+.2f} [{lo:.2f}, {hi:.2f}] {int((d[m]>0).sum())}:{int((d[m]<0).sum())}")
