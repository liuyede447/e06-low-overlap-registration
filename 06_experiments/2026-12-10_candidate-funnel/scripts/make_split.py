"""Choose the scenes and pairs of the two unused validation splits (see data_split/plan.md). Reads no method results.

Usage: python -I scripts/make_split.py
"""
import collections
import hashlib
import json
import pickle
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT.parents[1] / "04_data/external/predator"
SEED, CAP = 20261210, 20
EXCLUDE = re.compile(r"^(analysis-by-synthesis-apt2-|bundlefusion-office0_|rgbd-scenes-v2-scene_(09|10|11|12)$|sun3d-brown_bm_|7-scenes-heads$|sun3d-harvard_c11)")
ALLOWED = {(m, n) for m in ("numpy.core.multiarray", "numpy._core.multiarray") for n in ("_reconstruct", "scalar")} | {("numpy", "ndarray"), ("numpy", "dtype")}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def space(scene):
    """Scans of one physical space share a group."""
    if scene.startswith("bundlefusion-"):
        return scene.split("_")[0]
    if scene.startswith("analysis-by-synthesis-"):
        return re.sub(r"^(analysis-by-synthesis-(?:apt1|office2)).*", r"\1", scene)
    if scene.startswith("rgbd-scenes-v2-scene_"):
        n = int(scene[-2:])
        return f"rgbd-scenes-v2-{(n - 1) // 4}"
    if scene.startswith("sun3d-"):
        return re.sub(r"^(sun3d-(?:brown_cs|hotel_nips2012|hotel_sf|mit_32_d507|mit_46_ted_lab1|mit_76_417|mit_w20_athena)).*", r"\1", scene)
    return scene


def main():
    with open(PRED / "train_info.pkl", "rb") as f:
        info = SafeUnpickler(f, encoding="latin1").load()
    with open(PRED / "val_info.pkl", "rb") as f:
        dev = {s.split("/")[1] for s in SafeUnpickler(f, encoding="latin1").load()["src"]}
    ov = np.asarray(info["overlap"], dtype=float)
    scene = np.array([s.split("/")[1] for s in info["src"]])
    shared = sorted(dev & set(scene))
    assert all(EXCLUDE.match(x) for x in shared), shared  # dev scenes listed in train_info must be excluded
    rng = np.random.default_rng(SEED)
    picked = {}
    for s in sorted(set(scene)):
        if EXCLUDE.match(s):
            continue
        lo, hi = (np.flatnonzero((scene == s) & m) for m in ((ov > 0.1) & (ov <= 0.3), ov > 0.3))
        picked[s] = {k: sorted(int(i) for i in rng.permutation(v)[:CAP]) for k, v in (("lo", lo), ("hi", hi))}
    groups = collections.defaultdict(list)
    for s in picked:
        groups[space(s)].append(s)
    sets, load = {"V1": [], "V2": []}, {"V1": 0, "V2": 0}
    names = sorted(groups)
    order = [names[i] for i in rng.permutation(len(names))]
    for g in sorted(order, key=lambda g: -sum(len(picked[s]["lo"]) for s in groups[g])):  # stable: ties keep the random order
        t = min(load, key=lambda k: (load[k], k))
        sets[t] += groups[g]
        load[t] += sum(len(picked[s]["lo"]) for s in groups[g])
    out = {"seed": SEED, "cap_per_scene_and_bin": CAP, "train_info_sha256": hashlib.sha256((PRED / "train_info.pkl").read_bytes()).hexdigest(),
           "dev_scenes_in_train_info": shared,
           "excluded_scenes": sorted(s for s in set(scene) if EXCLUDE.match(s))}
    for k, v in sets.items():
        out[k] = {"n_scenes": len(v), "n_groups": len({space(s) for s in v}), "n_lo": sum(len(picked[s]["lo"]) for s in v),
                  "n_hi": sum(len(picked[s]["hi"]) for s in v), "scenes": {s: picked[s] for s in sorted(v)}}
    p = ROOT / "data_split/split.json"
    if p.exists():
        raise SystemExit("split.json exists; the split must not be redrawn")
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print({k: {x: out[k][x] for x in ("n_scenes", "n_groups", "n_lo", "n_hi")} for k in sets}, "excluded", len(out["excluded_scenes"]))
    for k in sets:
        print(k, sorted({space(s) for s in sets[k]}))


if __name__ == "__main__":
    main()
