"""Crash-safe training snapshots and resume, shared by baseline_ddqn.train and ppo_sb3.train.

A snapshot is a FULL training state (networks, optimizer, counters, every RNG, the replay buffer
for DDQN, the byte length of every CSV log) written under <out>/snapshot/:

    <out>/snapshot/step_000100000/   manifest.json (written LAST) + state files
    <out>/snapshot/.tmp-step_...     a snapshot being written (ignored, removed by the next one)

Atomicity: every file is written into a temp folder and fsync'ed, manifest.json (with the size
of every file) is written last, then the folder is renamed to step_<N>. A folder without a
manifest, or whose files do not match the sizes in it, is never loaded. Older snapshots are only
removed after the new one is complete, so a kill at any instant leaves at least one loadable
snapshot (or none, before the first).

Resume rule (both trainers, decide_resume()):
- --fresh                      ignore and delete <out>/snapshot, start from step 0
- summary.json status finished and --resume   nothing to do: exit 0 ("already finished")
- a valid snapshot exists and status != finished (or --resume)   resume from the newest one
- no snapshot                  start from step 0 (also with --resume: nothing to resume from)
A resume refuses (SystemExit) when the run's trajectory config hash differs from the snapshot's:
the same --out must continue the same experiment.

Logs: the snapshot records the byte length of metrics.csv / eval.csv / progress.csv at the
snapshot point; resume truncates each file to that length, so rows written after the snapshot
(and before the crash) are dropped and written again: no duplicated and no missing rows.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

SNAPSHOT_DIR = "snapshot"
MANIFEST = "manifest.json"
FORMAT = 1

# argparse dests that control snapshot/resume only (never part of the experiment's identity)
RESUME_ARG_KEYS = ("resume", "fresh", "snapshot_every", "snapshot_keep", "keep_snapshot")


# --- CLI -------------------------------------------------------------------------------------
def add_snapshot_args(p, default_every: int = 0, unit: str = "agent steps") -> None:
    """--snapshot-every / --snapshot-keep / --resume / --fresh / --keep-snapshot (all off by default)."""
    g = p.add_argument_group("snapshot / resume (mario_common.snapshot)")
    g.add_argument("--snapshot-every", type=int, default=default_every,
                   help=f"write a full resumable snapshot to <out>/snapshot/ every N {unit} "
                        f"(0 = off, the default; 100000 is a good value for 1M runs)")
    g.add_argument("--snapshot-keep", type=int, default=1,
                   help="complete snapshots to keep (default 1; the old one is deleted only after the new "
                        "one is complete, so 1 is crash-safe)")
    g.add_argument("--resume", action="store_true",
                   help="continue from the newest snapshot in --out (start from 0 if there is none; exit 0 "
                        "if summary.json says finished). Without this flag a run still auto-resumes when "
                        "<out>/snapshot exists and summary.json is not 'finished'")
    g.add_argument("--fresh", action="store_true", help="ignore and delete <out>/snapshot, start from step 0")
    g.add_argument("--keep-snapshot", action="store_true",
                   help="keep the snapshot folder after a finished run (default: deleted, it is GBs for DDQN)")


def check_snapshot_args(p, a) -> None:
    if a.snapshot_every < 0:
        p.error("--snapshot-every must be >= 0")
    if a.snapshot_keep < 1:
        p.error("--snapshot-keep must be >= 1")
    if a.resume and a.fresh:
        p.error("--resume and --fresh exclude each other")


# --- identity of a run -----------------------------------------------------------------------
def trajectory_config(args: Any, exclude: Iterable[str], extra: Mapping[str, Any] | None = None) -> dict:
    """The args that define the experiment (everything but bookkeeping), JSON-friendly."""
    skip = set(exclude) | set(RESUME_ARG_KEYS) | {"out"}
    cfg = {k: v for k, v in sorted(vars(args).items()) if k not in skip}
    if extra:
        cfg.update(extra)
    return json.loads(json.dumps(cfg, default=str))


def config_hash(cfg: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def config_diff(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    keys = sorted(set(a) | set(b))
    return [f"{k}: snapshot={a.get(k, '<missing>')!r} now={b.get(k, '<missing>')!r}"
            for k in keys if a.get(k, "<missing>") != b.get(k, "<missing>")]


# --- RNG ---------------------------------------------------------------------------------------
def capture_rng() -> dict:
    """Python random, numpy global, torch CPU and (if initialised) every CUDA device."""
    state: dict[str, Any] = {"python": random.getstate(), "numpy": np.random.get_state()}
    try:
        import torch

        state["torch"] = torch.get_rng_state()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            state["cuda"] = torch.cuda.get_rng_state_all()
    except ImportError:
        pass
    return state


def restore_rng(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    if "torch" in state:
        import torch

        torch.set_rng_state(state["torch"])
        if state.get("cuda") is not None and torch.cuda.is_available():
            cuda = state["cuda"]
            if len(cuda) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(cuda)
            else:
                print(f"[snapshot] warning: {len(cuda)} CUDA RNG states saved, {torch.cuda.device_count()} "
                      f"devices now; CUDA RNG not restored", flush=True)


# --- files -------------------------------------------------------------------------------------
def fsync_path(path: Path) -> None:
    with open(path, "rb+") as f:
        os.fsync(f.fileno())


def save_npy(path: Path, arr: np.ndarray) -> None:
    """np.save + fsync (no pickle)."""
    with open(path, "wb") as f:
        np.save(f, np.ascontiguousarray(arr), allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())


def save_torch(path: Path, obj: Any) -> None:
    import torch

    with open(path, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())


def load_torch(path: Path) -> Any:
    import torch

    # our own file (contains numpy RNG tuples etc.), so weights_only=False; tensors land on the CPU
    return torch.load(path, map_location="cpu", weights_only=False)


def file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def truncate_logs(out: Path, sizes: Mapping[str, int]) -> dict:
    """Cut each log back to its byte length at the snapshot. Returns {name: bytes dropped}."""
    dropped = {}
    for name, size in sizes.items():
        path = out / name
        now = file_size(path)
        if now < size:
            raise SystemExit(f"[snapshot] {path} is {now} bytes, shorter than at the snapshot ({size}); "
                             f"the log was changed outside the run. Refusing to resume (use --fresh).")
        if now > size:
            with open(path, "rb+") as f:
                f.truncate(size)
                f.flush()
                os.fsync(f.fileno())
        dropped[name] = now - size
    return dropped


def _retry(fn, attempts: int = 10) -> None:
    for i in range(attempts):  # Windows: a virus scanner / indexer may hold a handle for a moment
        try:
            fn()
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(0.2 * (i + 1))


def _rmtree(path: Path) -> None:
    if path.exists():
        _retry(lambda: shutil.rmtree(path))


# --- writing -----------------------------------------------------------------------------------
class SnapshotWriter:
    """with SnapshotWriter(out, step) as w: write files into w.dir; w.commit(meta) at the end."""

    def __init__(self, out: Path, step: int, keep: int = 1) -> None:
        self.root = Path(out) / SNAPSHOT_DIR
        self.step, self.keep = int(step), int(keep)
        self.name = f"step_{self.step:09d}"
        self.dir = self.root / f".tmp-{self.name}-{os.getpid()}"
        self.final = self.root / self.name
        self.committed = False
        self.t0 = time.perf_counter()

    def __enter__(self) -> "SnapshotWriter":
        self.root.mkdir(parents=True, exist_ok=True)
        _rmtree(self.dir)
        self.dir.mkdir()
        return self

    def commit(self, meta: Mapping[str, Any]) -> dict:
        files = {p.name: p.stat().st_size for p in sorted(self.dir.iterdir()) if p.is_file()}
        manifest = {"format": FORMAT, "step": self.step, "files": files, **meta}
        path = self.dir / MANIFEST
        with open(path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, default=str)
            f.flush()
            os.fsync(f.fileno())
        if self.final.exists():  # same step again (resumed from an older snapshot): replace it
            _rmtree(self.final)
        _retry(lambda: os.replace(self.dir, self.final))
        self.committed = True
        self.bytes = sum(files.values())
        self.seconds = time.perf_counter() - self.t0
        prune(self.root.parent, self.keep)
        return manifest

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self.committed:  # failed half-way: never leave a temp folder that looks real
            try:
                _rmtree(self.dir)
            except OSError:
                pass


def list_snapshots(out: Path) -> list[Path]:
    """Complete, verified snapshot folders, oldest first."""
    root = Path(out) / SNAPSHOT_DIR
    if not root.is_dir():
        return []
    good = []
    for d in sorted(root.glob("step_*")):
        if d.is_dir() and read_manifest(d) is not None:
            good.append(d)
    return good


def read_manifest(d: Path) -> dict | None:
    try:
        m = json.loads((d / MANIFEST).read_text(encoding="utf-8"))
        if m.get("format") != FORMAT:
            return None
        for name, size in m["files"].items():
            if file_size(d / name) != size:
                return None
        return m
    except (OSError, ValueError, KeyError, TypeError):
        return None


def prune(out: Path, keep: int) -> None:
    root = Path(out) / SNAPSHOT_DIR
    for d in list_snapshots(out)[:-keep]:
        _rmtree(d)
    for d in root.glob(".tmp-*"):  # leftovers of a killed writer (never our own: ours was renamed)
        try:
            _rmtree(d)
        except OSError:
            pass
    for d in root.glob("step_*"):  # incomplete / corrupt (no valid manifest) and older than the kept ones
        if d.is_dir() and read_manifest(d) is None:
            try:
                _rmtree(d)
            except OSError:
                pass


def remove_snapshots(out: Path) -> None:
    _rmtree(Path(out) / SNAPSHOT_DIR)


# --- deciding --------------------------------------------------------------------------------
def summary_status(out: Path) -> str | None:
    try:
        return json.loads((Path(out) / "summary.json").read_text(encoding="utf-8")).get("status")
    except (OSError, ValueError, AttributeError):
        return None


def decide_resume(out: Path, args: Any) -> tuple[str, Path | None]:
    """("fresh"|"resume"|"finished", snapshot dir). See the module docstring for the rule."""
    out = Path(out)
    if getattr(args, "fresh", False):
        remove_snapshots(out)
        return "fresh", None
    status = summary_status(out)
    snaps = list_snapshots(out)
    if status == "finished" and args.resume:
        if (out / SNAPSHOT_DIR).exists() and not getattr(args, "keep_snapshot", False):
            remove_snapshots(out)  # killed between the final summary.json and the snapshot cleanup
        return "finished", None
    if snaps and status != "finished":
        return "resume", snaps[-1]
    if snaps:  # finished run kept its snapshot (--keep-snapshot) and is started again without --resume
        remove_snapshots(out)
    elif (out / SNAPSHOT_DIR).exists():
        remove_snapshots(out)  # only temp/corrupt folders in it
    if args.resume:
        print(f"[snapshot] --resume: no complete snapshot in {out / SNAPSHOT_DIR}; starting from step 0", flush=True)
    return "fresh", None


def clear_stale_logs(out: Path, names: Iterable[str]) -> list[str]:
    """A run that starts from step 0 in an existing --out: delete the append-mode logs of the earlier
    attempt (MetricsWriter appends), e.g. a run killed before its first snapshot and relaunched by the
    queue with --resume. Without this, eval.csv / metrics.csv would hold that attempt's rows twice."""
    removed = []
    for name in names:
        path = Path(out) / name
        if path.is_file():
            _retry(path.unlink)
            removed.append(name)
    if removed:
        print(f"[snapshot] starting from step 0 in {out}: removed the earlier attempt's {', '.join(removed)}",
              flush=True)
    return removed


def check_config(snap_cfg: Mapping[str, Any], now_cfg: Mapping[str, Any], snap_hash: str, now_hash: str,
                 where: Path) -> None:
    if snap_hash != now_hash:
        diff = config_diff(snap_cfg, now_cfg)
        raise SystemExit(f"[snapshot] refusing to resume from {where}: the run config changed "
                         f"(hash {snap_hash} -> {now_hash}):\n  " + "\n  ".join(diff)
                         + "\nUse the original flags, or --fresh to start over.")
