"""Stage 7, evaluation only: recolored 1-1 (recolor.py, task B0) and the PPO + DDQN hybrid (hybrid.py, B3).

This file holds what the two scripts share: the protocol, finding + checking networks, and a resumable
process pool (one CSV per job; a job whose CSV exists is skipped). No torch import here.
"""
from __future__ import annotations

import csv
import hashlib
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Iterable

NETWORKS = Path(__file__).resolve().parents[5] / "node-networks" / "checkpoints"  # <repo>/../node-networks
EPISODES = 30
TEST_SEED = 1000
TUNE_SEED = 2000           # anything selected or tuned: this seed, on 1-1 only
RESERVED_LEVELS = ("5-1", "6-1")  # never evaluated here
PROTOCOL = {"eps": 0.05, "start_mode": "mixed", "random_start_max": 30, "max_steps_per_episode": 2000}


def check_level(level: str) -> str:
    if level in RESERVED_LEVELS:
        raise ValueError(f"level {level} is reserved and must not be evaluated")
    return level


def find_network(root: Path, run: str) -> tuple[Path | None, str]:
    """'<post>/<run>' -> (file, sha256), only if complete and equal to the post's SHA256SUMS.txt entry.

    (None, reason) if the file has not arrived (or has no checksum to check against yet). A wrong
    checksum raises: it must not be skipped silently.
    """
    post, name = run.split("/")
    for ext in ("pt", "zip"):
        path = root / post / name / f"checkpoint_final.{ext}"
        if path.is_file():
            break
    else:
        return None, "not downloaded"
    sums = root / post / "SHA256SUMS.txt"
    if not sums.is_file():
        return None, "no SHA256SUMS.txt yet"
    want = {}
    for line in sums.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            digest, rel = line.split(maxsplit=1)
            want[rel.strip().lstrip("*").replace("\\", "/")] = digest.lower()
    rel = f"{name}/{path.name}"
    if rel not in want:
        return None, f"{rel} not in SHA256SUMS.txt"
    with path.open("rb") as fh:
        got = hashlib.file_digest(fh, "sha256").hexdigest()
    if got != want[rel]:
        raise ValueError(f"{path}: sha256 {got} != {want[rel]}")
    return path, got


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Atomic: the file appears only when complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        fh.flush()
        os.fsync(fh.fileno())  # data on disk before the rename, so a crash cannot leave a renamed partial file
    os.replace(tmp, path)


def is_done(path: Path, episodes: int) -> bool:
    """True if path is a complete job CSV. A file that exists but is not complete raises (delete it, rerun)."""
    if not path.is_file():
        return False
    rows = read_csv(path)
    if len(rows) != episodes:
        raise ValueError(f"{path}: {len(rows)} rows, expected {episodes}; use another --out for a different protocol")
    # Row count alone misses a file cut inside its last row (OS crash / power loss): check that too.
    with open(path, "rb") as fh:
        fh.seek(-1, os.SEEK_END)
        if fh.read(1) != b"\n":
            raise ValueError(f"{path}: does not end with a newline (cut short?); delete it and rerun")
    for i, r in enumerate(rows):
        if None in r or None in r.values():
            raise ValueError(f"{path}: row {i} has a missing or extra field (cut short?); delete it and rerun")
        try:
            int(r["max_x"])
        except (KeyError, ValueError) as e:
            raise ValueError(f"{path}: row {i} max_x {r.get('max_x')!r} is not an integer; delete it and rerun") from e
    return True


def cpu_only() -> None:
    """Before torch is imported (parent and, by inheritance, the workers): no GPU, 1 thread per process."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"


def _init_worker() -> None:
    import torch

    torch.set_num_threads(1)


def run_jobs(fn: Callable[[dict], list[dict]], jobs: Iterable[dict], episodes: int, workers: int) -> int:
    """Run fn(job) -> rows for every job without a finished CSV at job["csv"]. Returns the failure count."""
    jobs = list(jobs)
    todo = [j for j in jobs if not is_done(Path(j["csv"]), episodes)]
    print(f"{len(jobs)} jobs: {len(jobs) - len(todo)} done before, {len(todo)} to run", flush=True)
    failed = 0
    if not todo:
        return 0
    import multiprocessing as mp

    with ProcessPoolExecutor(min(workers, len(todo)), mp_context=mp.get_context("spawn"),
                             initializer=_init_worker) as ex:
        futs = {ex.submit(fn, j): j for j in todo}
        for i, f in enumerate(as_completed(futs), 1):
            path = Path(futs[f]["csv"])
            try:
                rows = f.result()
                assert len(rows) == episodes, (len(rows), episodes)
                write_csv(path, rows)
                score = sum(r["max_x"] for r in rows) / len(rows)
                print(f"[{i}/{len(todo)}] {path.stem}: {score:.1f}", flush=True)
            except Exception:  # noqa: BLE001 - report, let the other jobs finish
                failed += 1
                print(f"[{i}/{len(todo)}] FAILED {path.stem}\n{traceback.format_exc()}", flush=True)
    return failed


# --- seed-level statistics used by both analysis scripts ---------------------------------------
def seed_stats(values, b: int = 10_000) -> dict[str, Any]:
    """Mean, sample SD and percentile-bootstrap 95% CI over seeds (n = 3: the CI is only a rough guide)."""
    import numpy as np

    v = np.asarray(values, float)
    m = v[np.random.default_rng(0).integers(0, len(v), size=(b, len(v)))].mean(axis=1)
    return {"n": len(v), "mean": round(float(v.mean()), 1),
            "sd": round(float(v.std(ddof=1)), 1) if len(v) > 1 else None,
            "ci95": [round(float(np.percentile(m, q)), 1) for q in (2.5, 97.5)] if len(v) > 1 else None,
            "per_seed": [round(float(x), 1) for x in v]}
