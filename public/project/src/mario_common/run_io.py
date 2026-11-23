"""Run input/output that every training or evaluation script needs, following the node rules.

Listener rules (alon/compute/listener-spec-proposed.md), and how this module covers them:
- write ONLY under the output folder (--out, else env MARIO_OUT)       -> resolve_out()
- stop cleanly when a file named STOP appears in it                     -> should_stop()
- metrics.csv, one row per episode / eval point, flushed as it goes     -> MetricsWriter
- summary.json, rewritten at the end (also after STOP or a crash)       -> write_summary() (atomic)
- record the exact code: MARIO_COMMIT, else .git read as plain text     -> git_commit() (no git process)
- no network, no subprocesses, no pip: nothing here does any of that.

Typical use:

    out = resolve_out(args)                       # Path, created
    set_seeds(args.seed)
    with MetricsWriter(out / "metrics.csv", COLUMNS) as metrics:
        ...
        metrics.write(row)
        if should_stop(out): ...
    write_summary(out, {"status": "finished", "git": git_commit(), "versions": versions(), ...})

baseline_ddqn.train uses these helpers too (since stage 2; its earlier private copies wrote the
same keys, so the stage-1 summary.json fields are unchanged; versions() only adds packages).
"""
from __future__ import annotations

import csv
import json
import os
import platform
import random
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

STOP_FILE = "STOP"
SUMMARY_FILE = "summary.json"

# Packages whose versions go into every summary.json (missing ones are recorded as None).
_PACKAGES = ("numpy", "gymnasium", "gym-super-mario-bros", "nes-py", "stable-baselines3",
             "opencv-python-headless", "PyYAML")


# --- output folder and STOP ----------------------------------------------------------------
def resolve_out(args: Any = None, create: bool = True) -> Path:
    """Return the run's output folder as an absolute Path (created unless create=False).

    `args` may be an argparse.Namespace (its `.out` is used), a str/Path, or None. When it gives
    no folder, the env variable MARIO_OUT (set by the listener) is used. Raises ValueError when
    neither is set, so a script never writes into a random working directory.
    """
    if args is None or isinstance(args, (str, os.PathLike)):
        out = args
    else:  # argparse.Namespace or any object with an `out` attribute (missing -> None)
        out = getattr(args, "out", None)
    if not out:
        out = os.environ.get("MARIO_OUT")
    if not out:
        raise ValueError("no output folder: pass --out or set MARIO_OUT")
    path = Path(out).resolve()
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def should_stop(out: str | os.PathLike) -> bool:
    """True when <out>/STOP exists (time limit, or Alon stopping the run). Save and exit 0 then."""
    return (Path(out) / STOP_FILE).exists()


# --- metrics.csv ---------------------------------------------------------------------------
class MetricsWriter:
    """Append-only CSV with a fixed header, flushed after every row.

    A new or empty file gets the header first. An existing file is appended to, but only if its
    header is exactly `columns` (otherwise ValueError: two different tables in one file would be
    unreadable). Rows are dicts; missing keys are written empty, unknown keys raise ValueError.
    Values that are None are written as empty cells.
    """

    def __init__(self, path: str | os.PathLike, columns: Sequence[str]) -> None:
        self.path = Path(path)
        self.columns = list(columns)
        if len(set(self.columns)) != len(self.columns):
            raise ValueError(f"duplicate column names in {self.columns}")
        exists = self.path.is_file() and self.path.stat().st_size > 0
        if exists:
            with open(self.path, newline="", encoding="utf-8") as f:
                header = next(csv.reader(f), [])
            if header != self.columns:
                raise ValueError(f"{self.path} has header {header}, expected {self.columns}")
        self._f = open(self.path, "a" if exists else "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._f, fieldnames=self.columns, extrasaction="raise")
        if not exists:
            self._writer.writeheader()
            self._f.flush()

    def write(self, row: Mapping[str, Any]) -> None:
        self._writer.writerow({k: ("" if v is None else v) for k, v in row.items()})
        self._f.flush()

    def write_many(self, rows: Iterable[Mapping[str, Any]]) -> None:
        for row in rows:
            self.write(row)

    def nbytes(self) -> int:
        """Bytes on disk after a flush (snapshot point; mario_common.snapshot.truncate_logs)."""
        self._f.flush()
        return os.fstat(self._f.fileno()).st_size

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()

    def __enter__(self) -> "MetricsWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# --- summary.json --------------------------------------------------------------------------
def write_summary(out: str | os.PathLike, summary: Mapping[str, Any], name: str = SUMMARY_FILE) -> Path:
    """Write `summary` as JSON to <out>/<name> atomically and return the path.

    Written to a temp file in the same folder, then os.replace()d over the old one, so a reader
    (the listener, or a crash in the middle) never sees half a file. Non-JSON values (Path,
    numpy scalars, ...) are written via str(). On Windows os.replace can fail for a moment while
    another process has the file open, so it retries a few times.
    """
    out = Path(out)
    target = out / name
    tmp = out / f".{name}.tmp"
    text = json.dumps(summary, indent=2, default=_json_default)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(5):
        try:
            os.replace(tmp, target)
            break
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.1 * (attempt + 1))
    return target


def _json_default(x: Any) -> Any:
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def utc_now() -> str:
    """ISO-8601 UTC timestamp, seconds precision (for started_at / finished_at)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --- provenance ----------------------------------------------------------------------------
def git_commit() -> dict:
    """{"commit", "branch", "source"} without starting git (the node forbids subprocesses).

    MARIO_COMMIT (set by the listener) wins; otherwise .git is read as plain text from the
    nearest parent folder of this file (worktrees and packed-refs are handled), up to the repo
    root this file belongs to (<root>/public/project/src/mario_common/run_io.py) and no further:
    a copy of the code without .git must not report the commit of a repo it happens to sit in.
    """
    if os.environ.get("MARIO_COMMIT"):
        return {"commit": os.environ["MARIO_COMMIT"], "branch": None, "source": "MARIO_COMMIT"}
    try:
        for parent in Path(__file__).resolve().parents[:5]:
            git = parent / ".git"
            if git.is_file():  # worktree: the file says "gitdir: <path>"
                git = Path(git.read_text(encoding="utf-8").split(":", 1)[1].strip())
            if not git.is_dir():
                continue
            head = (git / "HEAD").read_text(encoding="utf-8").strip()
            if not head.startswith("ref:"):  # detached HEAD
                return {"commit": head, "branch": None, "source": ".git"}
            ref = head.split(":", 1)[1].strip()
            branch = ref.removeprefix("refs/heads/")
            common = git
            if (git / "commondir").is_file():
                common = (git / (git / "commondir").read_text(encoding="utf-8").strip()).resolve()
            for base in (git, common):
                if (base / ref).is_file():
                    return {"commit": (base / ref).read_text(encoding="utf-8").strip(),
                            "branch": branch, "source": ".git"}
            packed = common / "packed-refs"
            if packed.is_file():
                for line in packed.read_text(encoding="utf-8").splitlines():
                    if line.endswith(" " + ref):
                        return {"commit": line.split()[0], "branch": branch, "source": ".git/packed-refs"}
            return {"commit": None, "branch": branch, "source": ".git"}
    except OSError:
        pass
    return {"commit": None, "branch": None, "source": "unavailable"}


def versions() -> dict:
    """Python, platform, torch (+ CUDA / HIP) and the Mario / RL package versions."""
    out: dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch

        out.update(torch=torch.__version__, cuda=torch.version.cuda,
                   hip=getattr(torch.version, "hip", None))
    except ImportError:
        out["torch"] = None
    for pkg in _PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


# --- seeds ---------------------------------------------------------------------------------
def set_seeds(seed: int, deterministic: bool = False) -> None:
    """Seed Python, numpy's global RNG and torch (all CUDA/HIP devices too).

    deterministic=True also asks torch for deterministic kernels (slower; for exact reruns).
    Env seeding is separate: pass the seed to env.reset(seed=...) / the evaluator.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # this process only
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
