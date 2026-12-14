"""Write results/scenes.json: the 314 SceneFun3D visits (one video each) in a fixed random order (seed 20261212), before any download.

python -I scripts/scenes.py <scenefun3d_repo>/benchmark_file_lists
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SEED, EXCLUDE = 20261212, {"421254", "421337"}  # 421254: single-scene pose check; 421337: ARKitScenes pilot
L = Path(sys.argv[1])
H = Path(__file__).resolve().parents[1]
meta = {r["video_id"].split(".")[0]: r for r in csv.DictReader(open(L / "arkitscenes/metadata.csv"))}
rows = []
for f, part in (("train_val_set_only_one_video.csv", "train_val"), ("test_set_only_one_video.csv", "test")):
    for r in csv.DictReader(open(L / f)):
        v, vid = r["visit_id"].strip(), r["video_id"].strip()
        if v in EXCLUDE:
            continue
        rows.append({"visit": v, "video": vid, "list": part, "arkitscenes_fold": meta[vid]["fold"]})
rows.sort(key=lambda r: int(r["visit"]))
order = [rows[i] for i in np.random.default_rng(SEED).permutation(len(rows))]
src = {f: hashlib.sha256((L / f).read_bytes()).hexdigest() for f in ("train_val_set_only_one_video.csv", "test_set_only_one_video.csv", "arkitscenes/metadata.csv")}
out = H / "results/scenes.json"
assert not out.exists(), "scenes.json is written once"
out.write_text(json.dumps({"seed": SEED, "excluded": sorted(EXCLUDE), "source_lists_sha256": src, "n": len(order), "order": order}, indent=1))
print(len(order), "scenes;", sum(r["list"] == "test" for r in order), "from the test list; folds", {f: sum(r["arkitscenes_fold"] == f for r in order) for f in ("Training", "Validation")})
