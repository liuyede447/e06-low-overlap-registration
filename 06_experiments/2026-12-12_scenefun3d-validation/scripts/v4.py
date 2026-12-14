"""The one run on V4 (SceneFun3D). Rules: results/protocol_candidate.md, frozen as results/plan.md. Adapted from
../2026-12-11_sun3d-new/scripts/v3.py; method, controls and trust models are imported unchanged.

Usage (WSL, venv pcr):
  python scripts/v4.py check              CPU. Pair list, counts, code and file hashes (incl. the V2 freeze and result,
                                          pair_motion.json), orthogonality of the reference rotations, dependency
                                          versions. Reads preparation metadata (reference poses of the pairs, per-scene
                                          JSON) and code; reads no point cloud, match or method result.
  python scripts/v4.py smoke --out DIR    GPU. Whole path (FPFH matches, method, 12 rows, same-pool arrays) on the
                                          excluded visit 421254 (pilot fragments), into DIR, which must not exist yet;
                                          prints matched / executed / skipped counts (results/smoke_421254/ is the
                                          earlier smoke and is not reused).
  python scripts/v4.py freeze --a1 all12
                                          Needs results/plan.md equal to reviews/final_plan_reviewed.md, both reviews
                                          ending in 可冻结, and results/user_authorization.txt with the user's words.
                                          Transactional: a staged copy is written first; an interrupted freeze is
                                          completed only by "freeze --a1 all12 --recover", which re-derives every
                                          field and finishes the same content (it cannot choose anything new).
  python scripts/v4.py matches            Needs freeze.json and the authorization. FPFH matches of the frozen pairs.
  python scripts/v4.py collect            Same, GPU alone. One stored .npz per pair; restartable, at most 3 restarts.
  python scripts/v4.py reseed             After verified recheck; frozen method alone, seeds + 7,000,000.
Nothing of V4 is matched, registered or scored unless freeze.json and the authorization exist.
"""
import argparse
import os
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parents[1]
E = H.parent
R = E.parent
V3, OLD, FUNNEL = E / "2026-12-11_sun3d-new", E / "2026-12-11_registration-accept", E / "2026-12-10_candidate-funnel"
sys.path[:0] = [str(H / "scripts"), str(V3 / "scripts"), str(OLD / "scripts"), str(FUNNEL / "scripts")]
FRAG, PAIRS = R / "04_data/processed/scenefun3d_v4/fragments", R / "04_data/processed/scenefun3d_v4/pairs"
PILOT = E / "2026-12-12_multiview-visibility-pilot/results/421254"
WANTED, SHIFT, CAP = 50, 7_000_000, 5000
OWN = ("v4", "v4_integrity", "v4_report", "v4_recheck", "process", "run_batch", "download", "scenes", "prep_summary", "camera_motion", "pair_motion", "power_joint", "power_hard")
AUTH = H / "results/user_authorization.txt"


from v4_integrity import (EXIT_RESOURCE, error_kind, IntegrityError, load_manifest, EXIT_PROGRAM, CommittedUnpublished, Ledger, atomic, environment, environment_complete, exclusive, log_error,
                          orthogonality, read, require, rows_sha256, sha, start, success, systematic, validate_history)

ROOT = H / "results"
Z = ROOT / "freeze.json"
HISTORY = ROOT / "runs.json"
STAGE = ROOT / "freeze.staging.json"
ROW_ORDER = ("FPFH keypoints in the order returned by extract_dev_fpfh.fpfh on the stored fragment; one-way nearest "
             "neighbour src -> dst, rows written in source-keypoint order; at most 5000 rows kept by "
             "subsample_indices(n, pair id, 5000, 'random_seeded'), i.e. numpy default_rng(1000 + id), sorted indices, "
             "original relative order kept; pair id = position in the frozen pair list; method seed = pair id "
             "(+7,000,000 in reseed). Per-pair rows digests are sealed in matches.manifest via the rows_sha256 field "
             "after the matches stage and before collect.")


def pairs():
    """Frozen pair list: scenes in the drawn order (first 50), qualified ones only, pairs in their stored order."""
    order = json.loads((H / "results/scenes.json").read_text(encoding="utf-8"))
    order = order if isinstance(order, list) else order.get("scenes", order.get("order"))
    visits = [str(v["visit"] if isinstance(v, dict) else v) for v in order][:WANTED]
    motion = json.loads((H / "results/pair_motion.json").read_text(encoding="utf-8"))["visits"]
    require(len(set(visits)) == 50 and not set(visits).intersection({"421254","421337"}), "visit count")
    out = []
    for v in visits:
        r = json.loads((H / f"results/scenes/{v}.json").read_text(encoding="utf-8"))
        require(str(r["visit"]) == v, "wrong scene")
        if not r["qualifies"]:
            continue
        require(len(r["pairs"]) == len(motion[v]["pairs"]), "motion count")
        for p, m in zip(r["pairs"], motion[v]["pairs"]):
            require((p["src"], p["tgt"]) == (m["src"], m["tgt"]), "motion mismatch")
            out.append({"id": len(out), "visit": v, "src": int(p["src"]), "tgt": int(p["tgt"]), "overlap": float(p["overlap"]), "truth": p["truth"],
                        "both_checkable": bool(p["both_checkable"]), "laser_deg": p.get("laser_deg"), "laser_m": p.get("laser_m"), "motion_m": float(m["motion_m"])})
    low = [p for p in out if .1 < p["overlap"] <= .3]
    high = [p for p in out if .3 < p["overlap"] <= 1]
    require((len(set(p["visit"] for p in out)), len(out), len(low), len(high),
             sum(p["both_checkable"] for p in low), sum(p["both_checkable"] for p in high),
             sum(p["motion_m"] > 1 for p in low)) == (42,1124,721,403,709,396,438), "V4 counts")
    require(len({(p["visit"],p["src"],p["tgt"]) for p in out}) == len(out), "duplicate")
    require(len({p["visit"] for p in high}) == 40 and sum(p["motion_m"] > 1 for p in high) == 227, "high counts")
    require(len({(p["visit"],p[k]) for p in out for k in ("src","tgt")}) == 713, "fragment count")
    require(hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()
            == "b2a0a2443c14410be97b5bc7fb3a8345b16096e695d1a4745d6bac1318d70f93",
            "pair order, reference or metadata changed")
    return out


def digest(P):
    h = hashlib.sha256(json.dumps(P, sort_keys=True).encode())
    for f in sorted({(p["visit"], k) for p in P for k in (p["src"], p["tgt"])}):
        h.update(bytes.fromhex(sha(FRAG / f[0] / f"cloud_bin_{f[1]}.npy")))
    return h.hexdigest()


def code():
    old = json.loads((OLD / "results/v2/freeze.json").read_text(encoding="utf-8"))["sha256"]
    for f, v in old.items():  # method and controls unchanged since V2
        require(sha((FUNNEL / f).resolve()) == v, f)
    used = {f"v3/scripts/{n}.py": sha(V3 / f"scripts/{n}.py") for n in ("v3", "v3_report", "trust_model")}
    own = {f"v4/scripts/{n}.py": sha(H / f"scripts/{n}.py") for n in OWN}
    res = {f"v4/results/{n}": sha(H / f"results/{n}") for n in ("plan.md", "scenes.json", "prelock.json", "prep_summary.json", "pair_motion.json", "power_joint.json") if (H / f"results/{n}").exists()}
    for n in ("power_hard.json", "svc_control_comparison.md"):  # protocol 11.9 materials: required, not optional (review S-R5-03)
        require((H / f"results/{n}").is_file(), "missing " + n)
        res[f"v4/results/{n}"] = sha(H / f"results/{n}")
    used["fpfh"] = sha(E / "2026-12-09_banditclique-reg/src/tools/extract_dev_fpfh.py")
    for name in ("supplement", "round2", "score_design"):
        used[name] = sha(FUNNEL / f"scripts/{name}.py")
    for name in ("freeze", "result"):
        used["v2/" + name] = sha(OLD / f"results/v2/{name}.json")
    return old | used | own | res


def approvals():
    plan = ROOT / "plan.md"
    require(plan.is_file() and AUTH.is_file(), "missing plan or authorization")
    require(sha(AUTH) == os.environ.get("V4_AUTH_SHA256"), "independent authorization digest required")
    scope = "V4 all12 freeze matches collect report recheck reseed " + sha(plan)
    require(AUTH.read_text(encoding="utf-8-sig").strip() == "APPROVE " + scope, "scope mismatch")
    require(sha(plan) == sha(H / "reviews/final_plan_reviewed.md") == sha(ROOT / "protocol_candidate.md"), "review copy mismatch")
    reviews = {}
    for name in ("final_codex.md", "final_antigravity.md"):
        r = H / "reviews" / name
        lines = [x.strip(" *。`") for x in r.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
        require(r.stat().st_mtime > plan.stat().st_mtime and lines and lines[-1] == "\u53ef\u51bb\u7ed3"
                and sha(plan) in lines, "missing review of exact plan " + name)
        reviews[name] = sha(r)
    require(len(set(reviews.values())) == 2, "duplicate reviews")
    lock = ROOT / "prelock.json"
    require(sha(lock) == "c737850fad377badfbd7b371ccda9691881b2fb52e8d914d824fa32d95d9da10", "prelock changed")
    data = read(lock)
    last = data["files"] | {a["file"]:a["sha256"] for a in data["amendments"]}
    require(all(sha(H / k) == v for k,v in last.items()), "prelock mismatch")
    require(sha(AUTH) == os.environ["V4_AUTH_SHA256"], "authorization changed")
    return dict(reviews=reviews, authorization_sha256=sha(AUTH), sha256=code())


def inputs(P):
    raw = R / "04_data/external/scenefun3d_v4/raw"
    h = hashlib.sha256(digest(P).encode())
    for scene in sorted((ROOT / "scenes").glob("*.json")):
        h.update(bytes.fromhex(sha(scene)))
        r = read(scene)
        if r["qualifies"]:
            folder = raw / r["visit"] / r["video"]
            for n in ["hires_poses.traj","lowres_wide.traj",r["video"]+"_refined_transform.npy",
                      "lowres_depth.zip","lowres_wide_intrinsics.zip"]:
                h.update(bytes.fromhex(sha(folder / n)))
    for f in sorted((FUNNEL / "results/round2b/pairs").glob("*.npz")):
        h.update(f.name.encode())
        h.update(bytes.fromhex(sha(f)))
    return dict(data_sha256=h.hexdigest(), pairs=len(P), low=721, a1_rows="all12")


def guard():
    require(Z.is_file(), "V4 sealed")
    require(not STAGE.exists(), "interrupted freeze: run freeze --recover")
    require(read(ROOT / "freeze.receipt") == sha(Z), "freeze changed")
    f = read(Z)
    require(f["environment"] == environment(), "dependency versions changed since the freeze")
    require(HISTORY.is_file(), "freeze completed but runs.json missing: refused (never recreated or reset)")
    history = read(HISTORY)
    validate_history(history, sha(Z))
    hits = systematic(ROOT, sha(Z), history)
    require(hits is None, f"systematic error, V4 not judged: {hits}")
    approval = approvals()
    require(all(f[k] == v for k,v in approval.items()), "approval or code changed")
    P = pairs()
    require(all(f[k] == v for k,v in inputs(P).items()), "input changed")
    return f,P


def check():
    P = pairs()
    lo = [p for p in P if p["overlap"] <= 0.3]
    print(len({p["visit"] for p in P}), "scenes,", len(lo), "low,", len(P) - len(lo), "high;", sum(p["both_checkable"] for p in lo), "low both checkable,",
          sum(p["both_checkable"] for p in P if p["overlap"] > 0.3), "high;", sum(p["motion_m"] > 1 for p in lo), "low pairs with motion > 1 m")
    print("frozen?", (H / "results/freeze.json").exists(), "authorized?", AUTH.exists())
    print("code hashes", len(code()), "pair metadata", hashlib.sha256(json.dumps(P, sort_keys=True).encode()).hexdigest())
    dev = np.array([orthogonality(p["truth"]) for p in P])
    print("reference rotations: max |R^T R - I|", float(dev[:, 0].max()), "det range", float(dev[:, 1].min()), float(dev[:, 1].max()))
    env = environment()
    print("environment", env, "complete" if environment_complete(env) else "INCOMPLETE: freeze would be refused")


def freeze_content():
    """Every field of freeze.json except the time, derived again from the files (used by freeze and recover)."""
    approval = approvals()
    P = pairs()
    from v3 import rules
    snapshot = inputs(P)
    model = rules()
    require(approval == approvals(), "approval changed during freeze")
    env = environment()
    require(environment_complete(env), f"dependency missing or without a version, freeze refused: {env}")
    return dict(**approval, **snapshot, rules=model, environment=env, row_order=ROW_ORDER)


def canonical(obj):
    """Text form for comparisons (distinguishes true from 1) and the digest atomic() will produce."""
    return json.dumps(obj, indent=1, sort_keys=True)


def finish_freeze(content):
    """Write freeze.json, runs.json and the receipt from the staged content; each step is atomic and checked."""
    if Z.exists():
        require(canonical(read(Z)) == canonical(content), "freeze.json differs from the staged content")
    else:
        atomic(Z, content)
    stamp = sha(Z)
    empty = dict(freeze=stamp, matches=[], pairs=[], reseed=[])
    if HISTORY.exists():
        require(read(HISTORY) == empty, "runs.json is not the empty history of this freeze")
    else:
        atomic(HISTORY, empty)
    receipt = ROOT / "freeze.receipt"
    if receipt.exists():
        require(read(receipt) == stamp, "receipt differs")
    else:
        atomic(receipt, stamp)
    STAGE.unlink()


def freeze(a1, recover=False):
    require(a1 == "all12", "all12 only")
    if not recover:
        require(not Z.exists() and not HISTORY.exists() and not STAGE.exists(), "all12 only, once")
        content = dict(freeze_content(), frozen_at=time.time())
        atomic(STAGE, content)
        finish_freeze(content)
        return
    require(STAGE.is_file(), "nothing to recover")
    staged = read(STAGE)
    t = staged.get("frozen_at")
    require(type(t) is float and np.isfinite(t) and 0 < t <= time.time(), "staged freeze without a valid time")
    require(canonical({k: v for k, v in staged.items() if k != "frozen_at"}) == canonical(freeze_content()),
            "staged freeze differs from the files")
    # read-only preflight: every file already written must be the one this staged content gives; nothing is written before
    receipt = ROOT / "freeze.receipt"
    if Z.exists():
        require(canonical(read(Z)) == canonical(staged), "freeze.json differs from the staged content")
        stamp = sha(Z)
        require(not HISTORY.exists() or read(HISTORY) == dict(freeze=stamp, matches=[], pairs=[], reseed=[]),
                "runs.json is not the empty history of this freeze")
        require(not receipt.exists() or (HISTORY.exists() and read(receipt) == stamp), "receipt differs or without runs.json")
    else:  # freeze.json is written first, so nothing later may exist without it
        require(not HISTORY.exists() and not receipt.exists(), "runs.json or receipt without freeze.json")
    finish_freeze(staged)


def build_matches(P, root_of, out_dir, log, ledger=None, nonce=None):
    """FPFH (parameters of V1-V3) on every fragment used, one-way nearest neighbour src -> dst, as in V3 build.py."""
    from sklearn.neighbors import NearestNeighbors
    sys.path.insert(0, str(E / "2026-12-09_banditclique-reg/src/tools"))
    from extract_dev_fpfh import fpfh
    out_dir.mkdir(parents=True, exist_ok=True)
    made = 0
    for v in dict.fromkeys(p["visit"] for p in P):
        todo = [p for p in P if p["visit"] == v and
                (f"{p['id']:05d}.npz" not in ledger.items if ledger else not (out_dir / f"{p['id']:05d}.npz").exists())]
        if not todo:
            continue
        t = time.perf_counter()
        try:  # shared by the visit's pairs: a fault here is logged for the visit, not for an invented pair
            D = {k: fpfh(np.load(root_of(v, k)).astype(np.float64)) for k in {i for p in todo for i in (p["src"], p["tgt"])}}
            N = {b: NearestNeighbors(n_neighbors=1).fit(D[b][1]) for b in {p["tgt"] for p in todo}}
        except Exception as exc:
            if not ledger:
                raise
            raise SystemExit(log_error(ROOT, "matches", f"visit:{v}", exc, nonce, ledger.stamp, scope="visit"))
        share = (time.perf_counter() - t) / len(todo)
        for p in todo:
            t = time.perf_counter()
            a, b = p["src"], p["tgt"]
            dst = out_dir / f"{p['id']:05d}.npz"
            try:
                i = N[b].kneighbors(D[a][1])[1][:, 0]
                big = bool(p["laser_deg"] is not None and (p["laser_deg"] > 2 or p["laser_m"] > 0.05))
                write = ledger.publish if ledger else np.savez_compressed
                x, y = D[a][0].astype(np.float32), D[b][0][i].astype(np.float32)
                write(dst, freeze=ledger.stamp if ledger else "smoke", match_s=share + time.perf_counter()-t,
                      kpts_src=x, kpts_dst=y, rows_sha256=rows_sha256(x, y), trans_gt=np.array(p["truth"], float), overlap=p["overlap"],
                      scene=v, building=v, src=str(root_of(v, a)), tgt=str(root_of(v, b)), suspect=big, both_checkable=p["both_checkable"], motion_m=p["motion_m"])
            except Exception as exc:  # not a method result: logged, the pair stays unwritten, the run stops
                if not ledger:
                    raise
                raise SystemExit(log_error(ROOT, "matches", dst.name, exc, nonce, ledger.stamp,
                                           committed=dst.name in ledger.items, published=dst.exists()))
            made += 1
            if ledger:
                continue
            with open(log, "a", encoding="utf-8") as h:
                h.write(f"{dst.name} {sha(dst)}\n")
        print(v, len(todo), "pairs matched", flush=True)
    return made


def manifest_probe(manifest, stamp):
    """Read the matches manifest once, before start(), for both the phase precondition and the ledger.
    Returns (state, payload). state: None (no manifest), True or False (a well-formed manifest of this freeze, sealed
    or not) or "damaged". payload is what the ledger gets after start(), so the manifest is never read twice:
    the parsed manifest (also for one of another phase or freeze: the ledger itself refuses it), or the IntegrityError
    of content that does not parse, has the wrong structure or still cannot be read after retries (re-raised inside
    logged()), or None when there is no manifest (the ledger then refuses one that appears later).
    A damaged manifest is not a precondition: the entry point goes on to start() and the run stops with exit 77
    (protocol 11.5). A resource failure while checking or reading exits 76 here, before start(): nothing is logged
    and no start is counted."""
    try:
        if not manifest.exists():
            return None, None
        m = load_manifest(manifest)
    except IntegrityError as exc:
        return "damaged", exc
    except Exception as exc:
        if error_kind(exc) == "resource":
            print(f"resource failure reading {manifest.name} before start(): {exc!r}; nothing started", flush=True)
            raise SystemExit(EXIT_RESOURCE)
        raise
    if m.get("phase") != "matches" or m.get("freeze") != stamp:
        return "damaged", m
    return m["sealed"], m


def probed_ledger(payload, *args, **kw):
    """The ledger for the matches manifest from the one read before start(): a stored integrity fault is raised here,
    inside logged(), and nothing is read again."""
    if isinstance(payload, Exception):
        raise payload
    return Ledger(*args, state=payload, probed=True, **kw)


def matches():
    _, P = guard()
    require(not (ROOT / "DONE").exists(), "already completed")
    state, m = manifest_probe(ROOT / "matches.manifest.json", sha(Z))
    require(state is not True, "matches already sealed")  # before start(): not a fault
    nonce = start(HISTORY, sha(Z), "matches")
    def body():
        ledger = probed_ledger(m, ROOT, PAIRS, "matches", sha(Z), P, FRAG)
        build_matches(P, lambda v, k: FRAG / v / f"cloud_bin_{k}.npy", PAIRS, None, ledger, nonce)
        ledger.seal()
    logged("matches", nonce, body)


def logged(phase, nonce, body):
    """After start(): a fault outside any pair (ledger set-up and checks, sealing, summaries) is logged for the phase.
    Pair and visit faults are logged where they occur and leave as SystemExit, which passes through here."""
    try:
        return body()
    except Exception as exc:
        pair = exc.pair if isinstance(exc, CommittedUnpublished) else None  # a ledger recovering keeps the pair
        raise SystemExit(log_error(ROOT, phase, pair, exc, nonce, sha(Z), scope="pair" if pair else "phase",
                                   committed=True if pair else None, published=False if pair else None))


def smoke_pairs():
    """Pairs of the excluded pilot visit 421254 (13 low-overlap pairs), truth from its fragment poses."""
    F = json.loads((PILOT / "fragments.json").read_text(encoding="utf-8"))["fragments"]
    out = []
    for q in json.loads((PILOT / "pairs.json").read_text(encoding="utf-8")):
        Ta, Tb = (np.array(F[str(k)]["pose"], float) for k in (q["src"], q["tgt"]))
        out.append({"id": len(out), "visit": "421254", "src": int(q["src"]), "tgt": int(q["tgt"]), "overlap": float(q["overlap"]), "truth": (np.linalg.inv(Tb) @ Ta).tolist(),
                    "both_checkable": True, "laser_deg": None, "laser_m": None, "motion_m": float(q.get("motion_m", 0.0))})
    return out


def run(files, out, frozen, seed_shift=0, alone=False, ledger=None, source=None, phase="pairs", nonce=None):
    import torch
    from v2 import DEV, Everything, save
    from holdout import subsample_indices
    out.mkdir(parents=True, exist_ok=True)
    import v2
    original = v2.answer
    timing = {}
    def timed(*args, **kw):
        torch.cuda.synchronize()
        t = time.perf_counter()
        result = original(*args, **kw)
        torch.cuda.synchronize()
        timing["primary_s"] = time.perf_counter() - t
        return result
    if ledger:
        save = ledger.publish
    if alone:
        answer = timed
    else:
        everything = Everything(None)

    def one(p, i):
        t = time.perf_counter()
        with np.load(p) as w:
            match_s = float(w["match_s"]) if "match_s" in w else 0.
            j = subsample_indices(len(w["kpts_src"]), i, CAP, mode="random_seeded")
            meta = {k: (str(w[k]) if w[k].dtype.kind == "U" else w[k].item()) for k in ("scene", "building", "overlap", "suspect", "both_checkable", "motion_m")}
            q = {"kpts_src": w["kpts_src"][j], "kpts_dst": w["kpts_dst"][j], "trans_gt": w["trans_gt"]}
            X, Y = (torch.tensor(np.load(str(w[k])).astype(np.float32), device=DEV) for k in ("src", "tgt"))  # float32 as in V2 (compare_svc_cloud.load_pth)
        torch.cuda.synchronize()
        meta.update(io_s=time.perf_counter()-t, match_s=match_s)
        meta |= {"dataset": "lo" if meta["overlap"] <= 0.3 else "hi", "match_file": p.name}  # not "file": that name collides with np.savez_compressed (v2.save); v3.py has the same latent bug
        if alone:  # reseed: the frozen method only
            s, d = (torch.as_tensor(q[k], device=DEV) for k in ("kpts_src", "kpts_dst"))
            T, v, _ = answer(s, d, X, Y, seed_shift + i)
            P, G = T.cpu().numpy().astype(float), np.asarray(q["trans_gt"], float)
            require("primary_s" in timing, "primary time missing")
            save(out / p.name, freeze=frozen, pose=P, truth=G, ok=success(P, G), **timing, **meta, **v)
        else:
            v2.answer = timed
            try:
                r = everything(q["kpts_src"], q["kpts_dst"], X, Y, q["trans_gt"], i)
            finally:
                v2.answer = original
            require("primary_s" in timing, "primary time missing")
            meta.update(timing)
            save(out / p.name, freeze=frozen, **{**meta, **r})

    t0 = time.time()
    executed = skipped = 0
    for n, p in enumerate(files, 1):
        i = int(p.stem)
        timing.clear()  # no pair may carry the primary time of the previous one
        try:  # integrity (stored file), program, file or resource fault: logged, nothing written, not a method failure
            if (out / p.name).exists():
                if ledger:
                    ledger.verify(out / p.name, p.name)
                skipped += 1
                continue
            if source:
                source.verify(p, p.name)
            one(p, i)
        except Exception as exc:
            if not ledger:
                raise
            raise SystemExit(log_error(ROOT, phase, p.name, exc, nonce, frozen,
                                       committed=p.name in getattr(ledger, "items", {}), published=(out / p.name).exists()))
        executed += 1
        try:  # after publication: the pair is committed and stays; a later start verifies and skips it
            torch.cuda.empty_cache()
        except Exception as exc:
            if not ledger:
                raise
            raise SystemExit(log_error(ROOT, phase, p.name, exc, nonce, frozen, committed=True, published=True))
        if n % 50 == 0:
            print(n, round(time.time() - t0), flush=True)
    print("DONE", len(files), "executed", executed, "skipped (already present)", skipped, round(time.time() - t0), flush=True)
    return executed, skipped


def smoke(out):
    """Excluded visit 421254 into a folder that does not exist yet, so that every pair is computed by the current code
    (results/smoke_421254/ keeps the earlier smoke and is never reused). Counts executed and skipped pairs."""
    require(out is not None and not Path(out).exists(), "smoke needs --out, a folder that does not exist yet")
    out = Path(out)
    P = smoke_pairs()
    require(len(P) == 13, "the pilot visit has 13 pairs")
    made = build_matches(P, lambda v, k: PILOT / f"fragment_{k}.npy", out / "matches", out / "matches.sha256")
    executed, skipped = run(sorted((out / "matches").glob("*.npz")), out / "pairs", "smoke")
    for f in sorted((out / "matches").glob("*.npz")):
        with np.load(f) as z:
            require("rows_sha256" in z.files and z["rows_sha256"].item() == rows_sha256(z["kpts_src"], z["kpts_dst"]), "rows digest " + f.name)
    for f in sorted((out / "pairs").glob("*.npz")):
        with np.load(f) as z:
            require(all(k in z.files and np.isfinite(float(z[k])) and float(z[k]) >= 0 for k in ("io_s", "match_s", "primary_s")), "timing " + f.name)
            require(str(z["freeze"]) == "smoke" and str(z["scene"]) == "421254", "smoke metadata " + f.name)
    summary = dict(pairs=len(P), matched=made, executed=executed, skipped=skipped, visit="421254",
                   results=len(list((out / "pairs").glob("*.npz"))))
    print(summary)
    require(made == executed == summary["results"] == len(P) and skipped == 0, "smoke did not compute every pair")
    atomic(out / "smoke_summary.json", dict(summary, status="complete"))  # written only when every check passed


def completed(P):
    stamp = sha(Z)
    source = Ledger(ROOT, PAIRS, "matches", stamp, P, FRAG, sealed=True)
    results = Ledger(ROOT, ROOT / "pairs", "pairs", stamp, P, FRAG, sealed=True)
    require(read(ROOT / "DONE") == dict(freeze=stamp, matches=sha(source.path),
            pairs=sha(results.path)), "DONE mismatch")
    return source


def verified_results():
    _, P = guard()
    completed(P)
    return sha(ROOT / "DONE")


def certificate(stamp):
    return dict(done=stamp, freeze=sha(Z), report=sha(ROOT / "result.json"))


def certify(stamp):
    before = sha(ROOT / "result.json")
    require(stamp == verified_results(), "results changed during recheck")
    result = read(ROOT / "result.json")
    require(result["stamp"] == stamp and result["freeze"] == sha(Z), "report binding")
    cert = certificate(stamp)
    require(cert["report"] == before, "report changed")
    atomic(ROOT / "recheck_ok.json", cert)


def collect():
    _, P = guard()
    require(not (ROOT / "DONE").exists(), "already completed")
    stamp = sha(Z)
    manifest = ROOT / "matches.manifest.json"
    state, m = manifest_probe(manifest, stamp)
    require(state is True or state == "damaged", "matches not sealed: run matches first")  # before start(); a damaged manifest goes on and is an integrity fault
    nonce = start(HISTORY, stamp, "pairs")
    def body():
        source = probed_ledger(m, ROOT, PAIRS, "matches", stamp, P, FRAG, sealed=True)
        dest = Ledger(ROOT, ROOT / "pairs", "pairs", stamp, P, FRAG)
        if not dest.state["sealed"]:
            run(sorted(PAIRS.glob("*.npz")), dest.folder, stamp, ledger=dest, source=source, phase="pairs", nonce=nonce)
        atomic(ROOT / "DONE", dict(freeze=stamp, matches=sha(source.path), pairs=dest.seal()))
    logged("pairs", nonce, body)


def verified_reseed():
    _, P = guard()
    info = read(ROOT / "reseed_summary.json")
    require(read(ROOT / "recheck_ok.json") == certificate(sha(ROOT / "DONE")), "stale recheck")
    ledger = Ledger(ROOT, ROOT / "reseed", "reseed", sha(Z), P, FRAG, sealed=True)
    require(info["manifest"] == sha(ledger.path) and info["certificate"] == sha(ROOT / "recheck_ok.json")
            and info["shift"] == SHIFT, "stale reseed")


def reseed():
    _, P = guard()
    require(not (ROOT / "reseed_summary.json").exists(), "reseed already completed")
    require(all((ROOT / n).is_file() for n in ("DONE", "result.json", "recheck_ok.json")), "collect, report and recheck required")
    require(read(ROOT / "recheck_ok.json") == certificate(sha(ROOT / "DONE")), "recheck required")
    nonce = start(HISTORY, sha(Z), "reseed")
    logged("reseed", nonce, lambda: reseed_body(P, nonce))


def reseed_body(P, nonce):
    source = completed(P)
    dest = Ledger(ROOT, ROOT / "reseed", "reseed", sha(Z), P, FRAG)
    if not dest.state["sealed"]:
        run(sorted(PAIRS.glob("*.npz")), dest.folder, sha(Z), SHIFT, True, dest, source, phase="reseed", nonce=nonce)
    summary = dict(shift=SHIFT, manifest=dest.seal(), certificate=sha(ROOT / "recheck_ok.json"))
    for name in sorted(dest.items):
        with np.load(dest.folder / name) as b, np.load(ROOT / "pairs" / name) as a:
            row = summary.setdefault(str(a["dataset"]), dict(n=0, baseline=0, reseed=0, wins=0, losses=0))
            x,y = bool(a["ok"]),bool(b["ok"])
            for key,value in dict(n=1, baseline=x, reseed=y, wins=y and not x, losses=x and not y).items():
                row[key] += int(value)
    atomic(ROOT / "reseed_summary.json", summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["check", "smoke", "freeze", "matches", "collect", "reseed"])
    ap.add_argument("--a1", choices=["all12"])
    ap.add_argument("--recover", action="store_true", help="finish an interrupted freeze with the same content")
    ap.add_argument("--out", type=Path, help="smoke only: a new folder for this smoke run")
    a = ap.parse_args()
    if a.what not in ("check","smoke"):
        if a.what != "freeze":
            require(Z.is_file(), "V4 sealed")
        else:
            require(a.a1 == "all12" and AUTH.exists(), "all12 authorization required")
        lock = exclusive(ROOT)
    if a.what == "freeze":
        freeze(a.a1, a.recover)
    elif a.what == "smoke":
        smoke(a.out)
    else:
        globals()[a.what]()
