"""Download the raw files of the first N scenes of results/scenes.json, in order, through the Gatekeeper download port. Download only:
nothing here reads the data beyond sizes and hashes.

python -I scripts/download.py <first_n> [<k> <m>]   |   python -I scripts/download.py --verify   (with k, m: only scenes whose position i in the order has i % m == k, so m copies run side by side)
URL rules follow SceneFun3D/scenefun3d data_downloader/download_utils/download_data.py (commit e37c166): SceneFun3D files live under
train/ when the ARKitScenes fold is Training and test/ otherwise; ARKitScenes files under raw/<fold>/<video>/.
Network errors are retried; a missing file (HTTP 404) is recorded and the scene is later judged unreadable.
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

H = Path(__file__).resolve().parents[1]
R = H.parents[1]
RAW = R / "04_data/external/scenefun3d_v4/raw"
LOG = R / "04_data/external/scenefun3d_v4/manifest.jsonl"
PROXY = "http://127.0.0.1:18391"
SF, AK = "https://cvg-data.inf.ethz.ch/scenefun3d/v1", "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw"


def files(s):
    v, vid, fold = s["visit"], s["video"], s["arkitscenes_fold"]
    sf = f"{SF}/{'train' if fold == 'Training' else 'test'}/{v}"
    return [(f"{sf}/{v}_laser_scan.ply", f"{v}_laser_scan.ply"), (f"{sf}/{v}_crop_mask.npy", f"{v}_crop_mask.npy"),
            (f"{sf}/{vid}/hires_poses.traj", f"{vid}/hires_poses.traj"),
            (f"{sf}/{vid}/{vid}_refined_transform.npy", f"{vid}/{vid}_refined_transform.npy"),
            (f"{AK}/{fold}/{vid}/lowres_wide.traj", f"{vid}/lowres_wide.traj"),
            (f"{AK}/{fold}/{vid}/lowres_depth.zip", f"{vid}/lowres_depth.zip"),
            (f"{AK}/{fold}/{vid}/lowres_wide_intrinsics.zip", f"{vid}/lowres_wide_intrinsics.zip")]


def remote_size(url):
    r = subprocess.run(["curl", "-sSI", "-x", PROXY, "--fail", "--max-time", "60", url], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.lower().startswith("content-length:"):
            return int(line.split(":", 1)[1])
    return None


def fetch(url, dst):
    """Returns ok, or a permanent 404, or a network failure (never a permanent verdict). Size is checked against the
    server's Content-Length after resuming (2026-12-12 review, M3)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    for attempt in range(1000):  # network errors: keep retrying
        r = subprocess.run(["curl", "-sS", "-x", PROXY, "--fail", "-C", "-", "--max-time", "3600", "-o", str(tmp), "-w", "%{http_code}", url],
                           capture_output=True, text=True)
        code = r.stdout.strip()[-3:]
        if code == "404":
            tmp.unlink(missing_ok=True)
            return {"ok": False, "http": 404}
        if r.returncode == 0 or code == "416":
            want = remote_size(url)
            if want is not None and tmp.exists() and tmp.stat().st_size == want:
                tmp.replace(dst)
                return {"ok": True, "remote_bytes": want}
            if want is not None and tmp.exists() and tmp.stat().st_size > want:
                tmp.unlink()  # a bad resume: start this file again
        time.sleep(min(60, 5 * (attempt + 1)))
    return {"ok": False, "error": "network: gave up"}


def verify():
    """HEAD every file in the manifest and compare with the local size (files fetched before the size check existed)."""
    bad = 0
    for rec in map(json.loads, LOG.read_text().splitlines()):
        for f in rec["files"]:
            if f.get("ok"):
                want, have = remote_size(f["url"]), (RAW / rec["visit"] / f["path"]).stat().st_size
                if want != have:
                    bad += 1
                    print("SIZE MISMATCH", rec["visit"], f["path"], have, want, flush=True)
    print("verify done,", bad, "mismatches", flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    if sys.argv[1] == "--verify":
        return verify()
    n = int(sys.argv[1])
    k, m = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 1)
    order = [s for i, s in enumerate(json.loads((H / "results/scenes.json").read_text())["order"][:n]) if i % m == k]
    done = set()  # a visit is done when its latest record is complete or misses files only by HTTP 404
    if LOG.exists():
        last = {d["visit"]: d for d in map(json.loads, (l for l in LOG.read_text().splitlines() if l.strip()))}
        done = {v for v, d in last.items() if d["complete"] or all(f["ok"] or f.get("http") == 404 for f in d["files"])}
    for s in order:
        if s["visit"] in done:
            continue
        rec = {"visit": s["visit"], "video": s["video"], "files": [], "start": time.strftime("%Y-%m-%d %H:%M:%S")}
        for url, rel in files(s):
            dst = RAW / s["visit"] / rel
            r = {"url": url, "path": rel} | (fetch(url, dst) if not dst.exists() else {"ok": True})
            if r["ok"]:
                r |= {"bytes": dst.stat().st_size, "sha256": sha(dst)}
            rec["files"].append(r)
        rec["complete"] = all(f["ok"] for f in rec["files"])
        rec["permanent_missing"] = [f["path"] for f in rec["files"] if f.get("http") == 404]
        rec["network_failure"] = any(not f["ok"] and f.get("http") != 404 for f in rec["files"])
        rec["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(s["visit"], "complete" if rec["complete"] else "MISSING", sum(f.get("bytes", 0) for f in rec["files"]) // 2**20, "MiB", flush=True)


if __name__ == "__main__":
    main()
