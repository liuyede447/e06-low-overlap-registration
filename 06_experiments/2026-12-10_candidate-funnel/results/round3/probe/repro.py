import sys, glob, time
from pathlib import Path
import numpy as np, torch
sys.dont_write_bytecode = True
sys.path.insert(0, "./research/06_experiments/2026-12-09_banditclique-reg/src/tools")
from extract_dev_fpfh import fpfh, load_pth
R = Path("./research/04_data")
def nn(a, b):
    a, b = (torch.tensor(x, device="cuda", dtype=torch.float64) for x in (a, b))
    return torch.cat([torch.cdist(x, b).argmin(1) for x in a.split(1000)]).cpu().numpy()
for name, root, sel in (("dev_fpfh", R / "external/predator/data/indoor", 12), ("holdout_v2", R / "external/predator_holdout", 6)):
    F = sorted((R / "processed" / name).glob("*.npz")); F = F[:: max(1, len(F) // sel)][:sel]
    print(name, len(list((R / 'processed' / name).glob('*.npz'))), {k: np.load(F[0])[k].shape for k in np.load(F[0]).files})
    for f in F:
        z = np.load(f); srcp, tgtp = root / str(z["src"]), root / str(z["tgt"])
        t = time.time(); s, fs = fpfh(load_pth(srcp)); d, fd = fpfh(load_pth(tgtp)); dt = time.time() - t
        same = s.shape == z["kpts_src"].shape and np.array_equal(s.astype(np.float32), z["kpts_src"])
        j = nn(fs, fd); m = np.all(d[j].astype(np.float32) == z["kpts_dst"], 1).mean() if same else float("nan")
        print(" ", f.stem, "points", s.shape[0], "src identical", same, "matches identical %.5f" % m, "extract s %.2f" % dt)
