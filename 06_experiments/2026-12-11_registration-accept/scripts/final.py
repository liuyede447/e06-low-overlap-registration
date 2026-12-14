"""The standard 3DMatch and 3DLoMatch test pairs with the frozen method and every control. Rules: results/v2/plan.md.

Usage (WSL): python scripts/final.py --part used|locked --kind fpfh|fcgf|predator [--limit N]
The four locked scenes are read only when results/final/unlock.json exists and names the current freeze.
"""
import argparse
import hashlib
import json
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from v2 import BASE, DEV, Everything, save
import usedhalf

OUT = HERE / "results/final"
USED = usedhalf.USED
LOCKED = ("7-scenes-redkitchen", "sun3d-home_at-home_at_scan1_2013_jan_1", "sun3d-home_md-home_md_scan9_2012_sep_30", "sun3d-hotel_uc-scan3", "sun3d-hotel_umd-maryland_hotel1", "sun3d-hotel_umd-maryland_hotel3", "sun3d-mit_76_studyroom-76-1studyroom2", "sun3d-mit_lab_hj-lab_hj_tea_nov_2_2012_scan1_erika")
LOCKED = tuple(s for s in LOCKED if s not in USED)


def permitted():
    """The unlock file must exist, name the freeze file by hash, and every frozen file must be unchanged."""
    u = json.loads((OUT / "unlock.json").read_text(encoding="utf-8"))
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    z = HERE / "results/v2/freeze.json"
    assert u["freeze"] == sha(z) and u["v2_result"] == sha(HERE / "results/v2/result.json"), "the unlock file belongs to another freeze or result"
    for f, h in json.loads(z.read_text(encoding="utf-8"))["sha256"].items():
        assert sha((BASE / f).resolve()) == h, f"frozen file changed: {f}"
    for f, h in u["sha256"].items():
        assert sha(HERE / f) == h, f"file changed after the unlock: {f}"
    return u


def main(part, kind, limit):
    if part == "locked":
        permitted()
        usedhalf.USED = LOCKED
    half = usedhalf.Half()
    keys = half.keys()
    if kind == "predator":  # same layout, same pairs, separate archive of the same authors
        half.m = zipfile.ZipFile(usedhalf.DATA / "external/MAC++/1/1tok_predator.zip")
    z = HERE / "results/v2/freeze.json"
    rule = json.loads(z.read_text(encoding="utf-8"))["rules"] if z.exists() else None
    out = OUT / (f"{part}_{kind}" if not limit else "smoke")
    out.mkdir(parents=True, exist_ok=True)
    run, t0 = Everything(rule), time.time()
    for i, key in enumerate(keys):
        p = out / f"{key[0]}_{re.sub('[^A-Za-z0-9-]', '_', key[1])}_{key[2]}_{key[3]}.npz"
        if p.exists() or (limit and i % (len(keys) // limit)):
            continue
        X, Y = (half.cloud(key[1], v).to(DEV) for v in key[2:])
        s, d, G, n = half.matches(key, kind, i)
        r = run(s, d, X, Y, G, i)
        save(p, scene=key[1], dataset="lo" if key[0] == "3DLoMatch" else "hi", pair=np.array(key[2:]), **r)
        if limit:
            print(p.stem, "frozen", r["ok"], "refined", r["native_refined"].astype(int), "RegScorer", bool(r["ok1"][r["reg"].argmax()]), flush=True)
        elif i % 100 == 0:
            print(i, round(time.time() - t0), flush=True)
    print("DONE", len(keys), round(time.time() - t0), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["used", "locked"], required=True)
    ap.add_argument("--kind", choices=["fpfh", "fcgf", "predator"], required=True)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    main(a.part, a.kind, a.limit)
