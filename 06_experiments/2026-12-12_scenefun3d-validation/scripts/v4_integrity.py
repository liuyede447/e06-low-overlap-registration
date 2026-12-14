"""V4 single writer. Commit digest before publishing each staged NPZ.

2026-12-13 additions (pre-freeze gap fixes, see results/protocol_candidate.md section 11):
success / rotation_error (one formula for the official label, a projected variant reported only),
rows_sha256 (match rows in written order), environment (dependency versions fixed at the freeze),
per-pair error log and the systematic-error stop.
Second round (Codex review reviews/pre_freeze_codex_1213.log, M1-M8): the stop is global across phases and bound to
this freeze and to the starts in runs.json; errors are classified by class hierarchy; integrity faults (a stored file
that fails its digest or validation) stop V4 at once; an item committed to the manifest but not yet renamed is logged
as such and published at the next start; missing dependencies refuse the freeze.
"""
import errno
import hashlib
import json
import os
import subprocess
import threading
import time
import traceback
import uuid
import zipfile
from pathlib import Path
import numpy as np

COS15 = np.cos(np.pi / 12)
RESOURCE_ERRNO = {errno.ENOMEM, errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)}
EXIT_RESOURCE, EXIT_PROGRAM = 76, 77
PHASES = ("matches", "pairs", "reseed")


class IntegrityError(RuntimeError):
    """A stored file failed its digest or its validation: V4 stops at once (not retried, not recomputed)."""


class CommittedUnpublished(RuntimeError):
    """The manifest already lists the item, the rename to its final name failed; the next start publishes it.
    Raised by the first publication and by the recovery at the next start alike, with the pair name kept."""

    def __init__(self, pair, message):
        super().__init__(message)
        self.pair = pair


KINDS = {"integrity", "committed_unpublished", "resource", "program"}
ROW_FIELDS = {"time", "freeze", "phase", "scope", "pair", "nonce", "kind", "type", "message", "traceback", "committed", "published"}


def success(P, G):
    """Official label, unchanged since V1 (collect.good, v4_report): tr(R_P^T R_G) >= 1 + 2 cos 15 deg and
    translation error <= 0.3 m, both bounds inclusive, reference rotation used as stored (not projected)."""
    P, G = np.asarray(P, float), np.asarray(G, float)
    return bool(np.isfinite(P).all() and np.trace(P[:3, :3].T @ G[:3, :3]) >= 1 + 2 * COS15
                and np.linalg.norm(P[:3, 3] - G[:3, 3]) <= .3)


def project(R):
    """Nearest rotation (SVD, det +1)."""
    U, _, Vt = np.linalg.svd(np.asarray(R, float))
    return U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def rotation_error(P, G, projected=False):
    """Degrees. stored: arccos((tr(R_P^T R_G) - 1) / 2) with R_G as stored (the official formula, clipped);
    projected: the same with R_G replaced by its nearest rotation. Reported side by side, never mixed."""
    P, G = np.asarray(P, float), np.asarray(G, float)
    if not np.isfinite(P).all():
        return float("nan")
    RG = project(G[:3, :3]) if projected else G[:3, :3]
    return float(np.degrees(np.arccos(np.clip((np.trace(P[:3, :3].T @ RG) - 1) / 2, -1, 1))))


def orthogonality(G):
    """max |R^T R - I| and det of a reference rotation."""
    R = np.asarray(G, float)[:3, :3]
    return float(np.abs(R.T @ R - np.eye(3)).max()), float(np.linalg.det(R))


def rows_sha256(x, y):
    """Digest of the match rows in the order written (float32 bytes and shapes), independent of npz compression."""
    h = hashlib.sha256()
    for a in (x, y):
        a = np.ascontiguousarray(np.asarray(a, np.float32))
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def environment():
    """Versions fixed at the freeze and compared at every later stage."""
    import platform
    out = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "sklearn", "open3d", "torch"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            out[name] = None
    if out["torch"]:
        import torch
        out["torch_cuda_build"] = torch.version.cuda  # CUDA version PyTorch was built for; not the driver or device
    return out


def environment_complete(env):
    """Every dependency imported and reports a version (refuse to freeze otherwise)."""
    return all(isinstance(env.get(k), str) and env[k].strip() not in ("", "unknown")
               for k in ("python", "numpy", "scipy", "sklearn", "open3d", "torch", "torch_cuda_build"))


def error_kind(exc):
    """integrity / committed_unpublished / resource / program, by class hierarchy (the kind sets the exit code only;
    the systematic stop counts the exception class name, protocol 11.5)."""
    if isinstance(exc, IntegrityError):
        return "integrity"
    if isinstance(exc, CommittedUnpublished):
        return "committed_unpublished"
    if isinstance(exc, (MemoryError, TimeoutError)) or any(c.__name__ == "OutOfMemoryError" for c in type(exc).__mro__):
        return "resource"
    if isinstance(exc, OSError) and exc.errno in RESOURCE_ERRNO:
        return "resource"
    return "program"


def log_error(root, phase, name, exc, nonce, stamp, scope="pair", committed=None, published=None):
    """One line per failed attempt, bound to the freeze and the start (nonce). scope: pair (name = pair file),
    visit (name = 'visit:<id>', shared FPFH or index of a visit) or phase (name None: outside any pair).
    The pair is not counted as a method failure. committed / published: whether the manifest already lists the pair
    and whether its final file exists when the fault occurred (None outside a pair), so that a fault after the
    commit is not described as "nothing written"; a later start verifies and skips committed items."""
    row = dict(time=time.time(), freeze=stamp, phase=phase, scope=scope, pair=name, nonce=nonce, kind=error_kind(exc),
               type=type(exc).__name__, message=str(exc)[:500], traceback=traceback.format_exc()[-4000:],
               committed=committed, published=published)
    with open(root / "errors.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return EXIT_RESOURCE if row["kind"] == "resource" else EXIT_PROGRAM


def systematic(root, stamp, history):
    """Global stop (protocol 11.5). Each row must belong to this freeze and to a start recorded in runs.json, else the
    log itself is a fault. An integrity row stops at once; otherwise the same (phase, pair or visit, exception class)
    in two different starts stops. Returns the reasons or None. Any phase checks all phases."""
    path = root / "errors.jsonl"
    if not path.exists():
        return None
    validate_history(history, stamp)
    starts = {(ph, r["nonce"]) for ph in PHASES for r in history[ph]}
    seen, hits = {}, []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            r = json.loads(line)
            ok = (isinstance(r, dict) and set(r) == ROW_FIELDS and r["kind"] in KINDS and r["phase"] in PHASES
                  and isinstance(r["type"], str) and r["type"] and isinstance(r["time"], (int, float))
                  and {"pair": isinstance(r["pair"], str) and r["pair"].endswith(".npz"),
                       "visit": isinstance(r["pair"], str) and r["pair"].startswith("visit:"),
                       "phase": r["pair"] is None}.get(r["scope"], False))
            bound = r["freeze"] == stamp and (r["phase"], r["nonce"]) in starts
        except (ValueError, KeyError, TypeError) as exc:
            raise IntegrityError(f"errors.jsonl line {n} unreadable") from exc
        if not ok:
            raise IntegrityError(f"errors.jsonl line {n} incomplete or invalid")
        if not bound:
            raise IntegrityError(f"errors.jsonl line {n} not bound to a start of this freeze")
        key = (r["phase"], r["pair"] or "<phase>", r["type"])  # phase-scope faults: same class in two starts also stops
        if r["kind"] == "integrity":
            hits.append(("integrity",) + key)
        seen.setdefault(key, set()).add(r["nonce"])
    hits += sorted(k for k, v in seen.items() if len(v) >= 2)
    return hits or None


def validate_history(history, stamp):
    """runs.json of this freeze: the three phases as lists of runs with a unique 32-hex nonce each (read-only check,
    shared by start() and the guard)."""
    ok = (isinstance(history, dict) and history.get("freeze") == stamp
          and all(isinstance(history.get(ph), list) for ph in PHASES))
    require(ok, "run history of another freeze or malformed", IntegrityError)
    nonces = [r.get("nonce") if isinstance(r, dict) else None for ph in PHASES for r in history[ph]]
    good = all(isinstance(x, str) and len(x) == 32 and all(c in "0123456789abcdef" for c in x) for x in nonces)
    require(good and len(set(nonces)) == len(nonces), "run history with an invalid or repeated nonce", IntegrityError)


def require(ok, message, error=RuntimeError):
    if not ok:
        raise error(message)


def intact(ok, message):
    require(ok, message, IntegrityError)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(1048576):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_manifest(path, tries=3, wait=0.5):
    """A stored manifest, parsed and structure-checked in one place for the entry points and the ledger.
    Content that does not parse or has the wrong structure is damaged evidence: IntegrityError.
    A resource failure (MemoryError, TimeoutError, ENOMEM, ENOSPC, EDQUOT; error_kind) passes through unchanged.
    Any other read failure (OSError) is retried; a manifest that still cannot be read is damaged evidence (protocol 11.5)."""
    for attempt in range(tries):
        try:
            m = read(path)
            break
        except OSError as exc:
            if error_kind(exc) == 'resource':  # TimeoutError and the resource errnos: never retried, never integrity
                raise
            if attempt == tries - 1:
                raise IntegrityError(f'manifest {path.name} cannot be read') from exc
            time.sleep(wait)
        except (ValueError, KeyError, TypeError) as exc:
            raise IntegrityError(f'unreadable manifest {path.name}') from exc
    intact(isinstance(m, dict) and isinstance(m.get('items'), dict) and isinstance(m.get('sealed'), bool),
           'malformed manifest')
    return m


def atomic(path, obj):
    tmp = path.with_name(path.name + '.writing')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def exclusive(root):
    import fcntl
    lock = (root / '.v4.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return lock


class Ledger:
    def __init__(self, root, folder, phase, stamp, pairs, fragments, sealed=False, state=None, probed=False):
        """state: the manifest as the entry point read it before start() (load_manifest), so the phase precondition and
        this ledger judge the same bytes. probed=True with state None: the entry point found no manifest, and one that
        appears afterwards is not read but refused. Otherwise (probed False, state None) the manifest is read here."""
        self.folder, self.phase, self.stamp = folder, phase, stamp
        self.path = root / (phase + '.manifest.json')
        self.expected = {f"{p['id']:05d}.npz": p for p in pairs}
        self.fragments = fragments
        self.state = dict(phase=phase, freeze=stamp, items={}, sealed=False)
        if state is not None:
            self.state = state
        elif probed:
            intact(not self.path.exists(), f'{self.path.name} appeared after the start check')
        elif self.path.exists():
            self.state = load_manifest(self.path)
        intact(self.state.get('phase') == phase and self.state.get('freeze') == stamp, 'foreign manifest')
        self.items = self.state['items']
        intact(self.items.keys() <= self.expected.keys(), 'unexpected pair id')
        if sealed:
            intact(self.state['sealed'], 'incomplete ' + phase)
        if self.state['sealed']:
            intact(self.items.keys() == self.expected.keys(), 'incomplete manifest')
        for name in self.items:
            dst = folder / name
            pending = dst.with_suffix('.pending')
            if not dst.exists() and not sealed and not self.state['sealed'] and pending.exists():
                self.verify(pending, name)
                try:
                    pending.replace(dst)
                except Exception as exc:  # same class and pair as at the first publication
                    raise CommittedUnpublished(name, f"{name} committed to the manifest, rename failed again") from exc
            self.verify(dst, name)
        intact({p.name for p in folder.glob('*.npz')} == self.items.keys(), 'untracked files')
        if not sealed:
            folder.mkdir(parents=True, exist_ok=True)

    def validate(self, dst, name):
        p = self.expected[name]
        v = p['visit']
        big = p['laser_deg'] is not None and (p['laser_deg'] > 2 or p['laser_m'] > .05)
        fields = dict(scene=v, building=v, suspect=big, freeze=self.stamp,
                      **{k:p[k] for k in ('motion_m','both_checkable','overlap')})
        match = self.phase == 'matches'
        if match:
            fields.update({k:str(self.fragments / v / f"cloud_bin_{p[k]}.npy") for k in ('src','tgt')})
        else:
            fields.update(match_file=name, dataset='lo' if p['overlap'] <= .3 else 'hi')
        with np.load(dst, allow_pickle=False) as z:
            for k, value in fields.items():
                intact(z[k].item() == value, f'{name} inconsistent {k}')
            intact(np.array_equal(z['trans_gt' if match else 'truth'], p['truth']), 'wrong truth')
            if match:
                x,y = z['kpts_src'],z['kpts_dst']
                intact(x.shape == y.shape and x.ndim == 2 and x.shape[1] == 3 and len(x)
                        and np.isfinite(x).all() and np.isfinite(y).all(), 'invalid matches')
                intact('rows_sha256' in z.files and z['rows_sha256'].item() == rows_sha256(x, y), 'match rows changed or reordered')
            else:
                intact(z['pose'].shape == (4,4) and z['ok'].size == 1, 'invalid result')
                if self.phase == 'pairs':
                    intact(z['native_pose'].shape == (6,4,4) and len(z['ok1']) == len(z['T1']), 'invalid controls')

    def verify(self, dst, name):
        intact(dst.is_file(), 'missing committed ' + name)
        intact(sha(dst) == self.items[name], 'changed ' + name)
        try:
            self.validate(dst, name)
        except (KeyError, ValueError, TypeError, EOFError, zipfile.BadZipFile) as exc:  # a committed file without a field, with a bad one, or not a readable archive
            raise IntegrityError(f'{name} unreadable: {exc!r}'[:300]) from exc

    def publish(self, dst, **fields):
        name = dst.name
        require(not self.state['sealed'] and name not in self.items and not dst.exists(), 'duplicate')
        tmp = dst.with_suffix('.pending')
        with tmp.open('wb') as f:
            np.savez_compressed(f, **fields)
            f.flush()
            os.fsync(f.fileno())
        try:
            self.validate(tmp, name)
        except IntegrityError as exc:  # a new item that breaks its contract is a program fault, not stored-file damage
            raise RuntimeError(f"{name} computed but invalid: {exc}") from None
        self.items[name] = sha(tmp)
        atomic(self.path, self.state)
        try:
            tmp.replace(dst)
        except Exception as exc:  # the manifest already lists it: Ledger() publishes the .pending file at the next start
            raise CommittedUnpublished(name, f"{name} committed to the manifest, rename failed; published at the next start") from exc

    def seal(self):
        require(self.items.keys() == self.expected.keys(), 'missing pairs')
        self.state['sealed'] = True
        atomic(self.path, self.state)
        return sha(self.path)


def free_gib():
    ps = '/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe'
    return int(subprocess.check_output([ps, '-NoProfile', '-Command',
        '(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory'], timeout=12).strip()) / 1048576


def start(path, stamp, phase):
    history = read(path)
    validate_history(history, stamp)
    hits = systematic(path.parent, stamp, history)
    require(hits is None, f'systematic error, V4 not judged: {hits}')
    runs = history[phase]
    def receipt(r):
        return path.parent / (phase + '-' + uuid.UUID(hex=r['nonce']).hex + '.stop.json')

    def evidence(r):
        return dict(freeze=stamp, phase=phase, pid=r['pid'], nonce=r['nonce'],
                    start=r['start'], samples=r['stop'], exit_code=75)

    for r in runs:
        if 'stop' in r:
            a,b = r['stop']
            require(a[0] == b[0] == r['nonce'] and a[1] >= r['start'] and b[1]-a[1] >= 15
                    and all(0 <= s[2] < 1.5 for s in (a,b)), 'bad stop evidence')
            require(receipt(r).is_file() and read(receipt(r)) == evidence(r), 'missing or changed stop receipt')
    exempt = sum('stop' in r for r in runs)
    require(len({r['nonce'] for r in runs}) == len(runs) and exempt <= 3 and len(runs)-exempt < 4,
            'restart limit or duplicate receipt')
    require(free_gib() >= 4, 'below 4 GiB free')
    run = dict(nonce=uuid.uuid4().hex, pid=os.getpid(), start=time.time())
    runs.append(run)
    atomic(path, history)
    def monitor():
        low = []
        while True:
            time.sleep(15)
            try:
                free = free_gib()
            except Exception:
                os._exit(74)
            low = low + [[run['nonce'], time.time(), free]] if free < 1.5 else []
            if len(low) == 2:
                if exempt < 3:
                    run['stop'] = low
                    atomic(receipt(run), evidence(run))
                else:
                    run['counted_stop'] = low
                atomic(path, history)
                os._exit(75)
    def guarded():
        try:
            monitor()
        finally:
            os._exit(74)  # a failed receipt must not silently disable the watchdog
    threading.Thread(target=guarded, daemon=True).start()
    return run['nonce']

