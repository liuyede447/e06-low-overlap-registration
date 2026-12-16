"""Pairs, clouds, matches and stored E06 results for every group of plan.md. Read only; nothing of the earlier experiments is written.

Poses map the first cloud to the second. KITTI is in method units (metres / 6, camera axes) as in kitti.py.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
E = HERE.parent
RA, GT, V4, CX, F = E / "registration_evaluation", E / "geotransformer", E / "scenefun3d", E / "verification_controls", E / "candidate_selection"
DATA = E.parent / "04_data"
OUT = HERE / "results"
sys.path[:0] = [str(RA / "scripts"), str(F / "scripts"), str(F / "src"), str(E / "feature_preparation/src/tools")]
FRONT = ("fpfh", "fcgf", "predator", "geotr")
GROUPS = ("v4",) + tuple(f"lo_{k}" for k in FRONT) + ("kitti",)
SIZE = {"v2": 640, "v4": 721, "v4hi": 403, "kitti": 1968, **{f"lo_{k}": 905 for k in FRONT}, **{f"used_{k}": 876 for k in ("fpfh", "fcgf")}}
W = json.loads((F / "results/freeze.json").read_text(encoding="utf-8"))["config"]["weights"]
LIMIT = {"10m": 0.6, "lc0": 0.6, "lc1": 1.2, "lc2": 1.8}


def read(p):
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def save(p, **r):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".partial")
    with open(tmp, "wb") as h:
        np.savez_compressed(h, **r)
    tmp.replace(p)


def good(T, G, sub=None):
    """Success of poses T (n, 4, 4) against G: 15 deg and 0.30 m indoors, 5 deg and 0.6/1.2/1.8 m on KITTI. Non-finite poses fail."""
    T, G = np.asarray(T, float).reshape(-1, 4, 4), np.asarray(G, float)
    c = ((T[:, :3, :3] * G[:3, :3]).sum((1, 2)) - 1) / 2
    t = np.linalg.norm(T[:, :3, 3] - G[:3, 3], axis=1)
    ok = np.isfinite(T).all((1, 2))
    if sub is None:
        return ok & (c >= np.cos(np.radians(15))) & (t <= 0.3)
    return ok & (c >= np.cos(np.radians(5))) & (6 * t <= LIMIT[sub])


def cap(s, d, seed):
    if len(s) > 5000:
        j = np.sort(np.random.default_rng(1000 + seed).choice(len(s), 5000, replace=False))
        return s[j], d[j], j
    return s, d, np.arange(len(s))


class Group:
    """ids() lists the pairs in a fixed order; get(id) returns one pair."""

    def __init__(self, name):
        self.name, self.low = name, not name.endswith("hi")
        getattr(self, "_" + ("lo" if name.startswith(("lo_", "used_")) else "v4" if name.startswith("v4") else name))()
        assert len(self.items) == SIZE[name], (name, len(self.items))

    def ids(self):
        return list(self.items)

    # --- V2, only to repeat the earlier SVC numbers
    def _v2(self):
        self.items = {p.stem: p for p in sorted((RA / "results/v2/pairs").glob("*.npz")) if str(np.load(p)["dataset"]) == "lo"}
        from extract_dev_fpfh import load_pth
        self.load = load_pth

    def _get_v2(self, k):
        z, q = read(self.items[k]), read(DATA / f"processed/holdout_v2/{k}.npz")
        X, Y = (np.asarray(self.load(DATA / "external/predator_holdout" / str(q[v])), np.float32) for v in ("src", "tgt"))
        s, d, _ = cap(q["kpts_src"].astype(np.float32), q["kpts_dst"].astype(np.float32), int(k))
        return z, X, Y, s, d, int(k), str(z["scene"]), None

    # --- V4
    def _v4(self):
        R = V4 / "results/pairs"
        self.items = {p.stem: p for p in sorted(R.glob("*.npz")) if (str(np.load(p)["dataset"]) == "lo") == self.low}

    def _get_v4(self, k):
        z, q = read(self.items[k]), read(DATA / f"processed/scenefun3d_v4/pairs/{k}.npz")
        assert str(z["match_file"]) == k + ".npz" and np.array_equal(z["truth"], q["trans_gt"]) and str(z["scene"]) == str(q["scene"])
        s, d = (np.ascontiguousarray(q[v], np.float32) for v in ("kpts_src", "kpts_dst"))
        h = hashlib.sha256()
        for v in (s, d):
            h.update(str(v.shape).encode())
            h.update(v.tobytes())
        assert h.hexdigest() == str(q["rows_sha256"]), "match rows differ from the stored digest"
        root = DATA / "processed/scenefun3d_v4/fragments"
        X, Y = (np.load(root / Path(str(q[v])).parent.name / Path(str(q[v])).name).astype(np.float32) for v in ("src", "tgt"))
        assert Path(str(q["src"])).parent.name == str(z["scene"]) == Path(str(q["tgt"])).parent.name
        self.rows = s, d, [root / Path(str(q[v])).parent.name / Path(str(q[v])).name for v in ("src", "tgt")]
        s, d, self.j = cap(s, d, int(k))
        return z, X, Y, s, d, int(k), str(z["scene"]), None

    # --- 3DLoMatch, four locked or four development-used scenes
    def _lo(self):
        part, self.kind = self.name.split("_")
        import usedhalf
        import final
        if part == "lo":
            final.permitted()
        scenes = final.LOCKED if part == "lo" else final.USED
        assert len(scenes) == 4 and ("7-scenes-redkitchen" in scenes) == (part == "used")
        usedhalf.USED = scenes
        self.half = usedhalf.Half()
        keys = self.half.keys()
        if self.kind == "predator":
            import zipfile
            self.half.m = zipfile.ZipFile(DATA / "external/MAC++/1/1tok_predator.zip")
        root = GT / "results/locked_geotr" if self.kind == "geotr" else RA / f"results/final/{'locked' if part == 'lo' else 'used'}_{self.kind}"
        self.items = {}
        for i, k in enumerate(keys):
            if k[0] == "3DLoMatch":
                stem = f"{k[0]}_{re.sub('[^A-Za-z0-9-]', '_', k[1])}_{k[2]}_{k[3]}"
                self.items[stem] = (i, k, root / (stem + ".npz"))

    def _get_lo(self, k):
        i, key, p = self.items[k]
        z = read(p)
        X, Y = (self.half.cloud(key[1], v).cpu().numpy().astype(np.float32) for v in key[2:])
        if self.kind == "geotr":
            g = read(GT / f"results/geotr_locked/{key[0]}_{key[1]}_{key[2]}_{key[3]}.npz")
            assert int(g["index"]) == i
            s, d, _ = cap(g["s"].astype(np.float32), g["d"].astype(np.float32), i)
        else:
            s, d, G, _ = self.half.matches(key, self.kind, i)
            assert np.allclose(G, z["truth"])
        return z, X, Y, s, d, i, f"{key[1]}/{key[2]}", None  # fragments: pairs that share their first cloud

    # --- KITTI, 10-30 m
    def _kitti(self):
        from kitti import Kitti
        self.K = Kitti()
        L = json.loads((RA / "results/kitti/split.json").read_text())["check"]
        self.items = {f"{sub}_{num}": (sub, folder, num, group) for sub, folder, num, group in L if sub in ("lc1", "lc2")}

    def _get_kitti(self, k, pool=True):
        sub, folder, num, group = self.items[k]
        s, d, X, Y, G, _ = self.K.load((folder, num))
        z = read(RA / f"results/kitti/check/{k}.npz")
        assert int(z["group"]) == group
        z["truth"], z["n"] = G, len(s)
        if pool:
            z["T1"] = read(OUT / f"kitti_pool/{k}.npz")["T1"]
        z["ok1"] = (z["err1"][:, 0] <= 5) & (6 * z["err1"][:, 1] <= LIMIT[sub])
        z["ok"] = z["ok1"][int(z["best"])]
        return z, X, Y, s, d, int(num), str(group), sub

    def get(self, k, **a):
        z, X, Y, s, d, seed, cluster, sub = getattr(self, "_get_" + ("lo" if self.name.startswith(("lo_", "used_")) else "v4" if self.name.startswith("v4") else self.name))(k, **a)
        assert len(s) == int(z["n"]), (k, len(s), int(z["n"]))
        return dict(id=k, z=z, X=X, Y=Y, s=s, d=d, seed=seed, cluster=cluster, sub=sub, G=np.asarray(z["truth"], float), e06=int(z["ok"]))


if __name__ == "__main__":  # every group opens, counts and recalls match the stored ones
    for n in sys.argv[1:] or ("v2", "v4", "v4hi", "lo_fpfh", "lo_fcgf", "lo_predator", "lo_geotr", "used_fpfh", "used_fcgf"):
        g = Group(n)
        k = g.ids()
        r = [g.get(q) for q in k[:: len(k) // 6]]
        print(n, len(k), "labels of stored pools repeat:", all(np.array_equal(good(v["z"]["T1"], v["G"], v["sub"]), v["z"]["ok1"]) for v in r if "T1" in v["z"]), "matches", [len(v["s"]) for v in r], "points", len(r[0]["X"]), flush=True)
