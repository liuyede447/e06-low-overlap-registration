"""Do the Predator matches of the MAC++ archive lie on the fragments we load? Median distance of the matched points to their own cloud, per benchmark and scene, used scenes only.
python scripts/predator_layout.py [locked]   (WSL) -> results/final/predator_layout.json (or predator_layout_locked.json)
With "locked" the four locked scenes are checked, only after final.permitted() accepts results/final/unlock.json (added 2026-12-14).
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "2026-12-10_candidate-funnel/scripts"))
import usedhalf

LOCKED_PART = sys.argv[1:] == ["locked"]
if LOCKED_PART:
    sys.path.insert(0, str(HERE / "scripts"))
    import final
    final.permitted()
    usedhalf.USED = final.LOCKED
h = usedhalf.Half()
keys = h.keys()
h.m = zipfile.ZipFile(usedhalf.DATA / "external/MAC++/1/1tok_predator.zip")
out = {}
for bench in ("3DLoMatch", "3DMatch"):
    for s in usedhalf.USED:
        ks = [k for k in keys if k[0] == bench and k[1] == s]
        d = []
        for k in ks:
            a, b, _, _ = h.matches(k, "predator", 0)
            X, Y = (h.cloud(s, v).numpy() for v in k[2:])
            d.append(max(np.median(cKDTree(X).query(a)[0]), np.median(cKDTree(Y).query(b)[0])))
        d = np.array(d)
        out[f"{bench}/{s}"] = {"pairs": len(d), "on_the_clouds": int((d < 0.01).sum()), "median_m": float(np.median(d)), "max_m": float(d.max())}
        print(bench, s, out[f"{bench}/{s}"], flush=True)
(HERE / f"results/final/predator_layout{'_locked' if LOCKED_PART else ''}.json").write_text(json.dumps(out, indent=1))
