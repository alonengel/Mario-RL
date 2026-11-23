"""Check that a hard-killed and resumed run equals an uninterrupted one (both trainers).

    python public/project/scripts/resume_check.py --out <scratch dir>            (DDQN + PPO, ~3-6 min)
    python public/project/scripts/resume_check.py --out <dir> --only ddqn --device cpu

For each trainer it runs, with the same small config:
  ref     no snapshots, uninterrupted (the default path, as at commit a67aef0)
  snap    --snapshot-every N, uninterrupted            -> must equal ref
  killed  --snapshot-every N, hard-killed (process tree, like a power cut) a few seconds after
          each of the first --kills snapshots, relaunched each time with --resume -> must equal ref
and compares metrics.csv / eval.csv / progress.csv (every column but wall-clock time) and the
final weights (DDQN: online+target net and Adam state; PPO: policy). Exit 0 only if all equal.
On CUDA it adds --deterministic (cuDNN/cuBLAS kernels are otherwise not run-to-run exact).

A development tool, not a compute-node job (it starts and kills processes). Standard library +
torch (for reading the checkpoints).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
WALL = {"wall_time", "time/fps", "time/time_elapsed"}

DDQN = ["--total-steps", "2500", "--burnin", "300", "--buffer-size", "2000", "--sync-every", "400",
        "--eval-every", "1000", "--eval-episodes", "1", "--eval-max-steps", "100", "--print-every", "0",
        "--save-every", "0", "--seed", "3"]
DDQN_SNAP = 700
PPO = ["--total-steps", "6144", "--n-envs", "2", "--n-steps", "256", "--batch-size", "128", "--eval-every", "3072",
       "--eval-episodes", "1", "--eval-max-steps", "60", "--print-every", "0", "--seed", "2"]
PPO_SNAP = 2000


def kill_tree(p: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    else:
        p.kill()
    p.wait()


def snaps(out: Path) -> list[str]:
    d = out / "snapshot"
    return sorted(x.name for x in d.glob("step_*")) if d.is_dir() else []


def run(cmd: list[str], log: Path) -> int:
    with open(log, "w") as f:
        return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)


def run_killed(cmd: list[str], out: Path, kills: int, wait: float, logdir: Path) -> list[str]:
    notes = []
    for k in range(kills + 1):
        before = snaps(out)
        with open(logdir / f"{out.name}_attempt{k}.log", "w") as f:
            p = subprocess.Popen(cmd + (["--resume"] if k else []), stdout=f, stderr=subprocess.STDOUT)
            if k == kills:
                p.wait()
                notes.append(f"attempt {k}: ran to the end (rc {p.returncode})")
                break
            while p.poll() is None and (not snaps(out) or snaps(out) == before):
                time.sleep(0.3)
            if p.poll() is not None:
                notes.append(f"attempt {k}: ended before a new snapshot (rc {p.returncode})")
                break
            time.sleep(wait)
            if p.poll() is None:
                kill_tree(p)
                notes.append(f"attempt {k}: killed {wait:.0f} s after {snaps(out)[-1]}")
    return notes


def rows(path: Path):
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: v for k, v in r.items() if k not in WALL} for r in csv.DictReader(f)]


def compare(a: Path, b: Path) -> tuple[bool, list[str]]:
    import torch

    ok, lines = True, []
    for name in ("metrics.csv", "eval.csv", "progress.csv"):
        ra, rb = rows(a / name), rows(b / name)
        if ra is None and rb is None:
            continue
        same = ra == rb
        ok &= same
        lines.append(f"{name} {'identical' if same else 'DIFFERENT'} ({len(ra or [])} vs {len(rb or [])} rows)")
    if (a / "checkpoint_final.pt").exists():
        ca, cb = (torch.load(p / "checkpoint_final.pt", weights_only=False) for p in (a, b))
        same = all(torch.equal(ca["model"][k], cb["model"][k]) for k in ca["model"]) and all(
            torch.equal(x, y) for sa, sb in zip(ca["optimizer"]["state"].values(), cb["optimizer"]["state"].values())
            for x, y in zip(sa.values(), sb.values()))
        ok &= same
        lines.append(f"checkpoint_final.pt nets + Adam {'bit-identical' if same else 'DIFFERENT'}")
    if (a / "checkpoint_final.zip").exists():
        def params(p):
            with zipfile.ZipFile(p / "checkpoint_final.zip") as z:
                return torch.load(io.BytesIO(z.read("policy.pth")), weights_only=False)
        x, y = params(a), params(b)
        same = all(torch.equal(x[k], y[k]) for k in x)
        ok &= same
        lines.append(f"checkpoint_final.zip policy {'bit-identical' if same else 'DIFFERENT'}")
    sa = json.loads((b / "summary.json").read_text(encoding="utf-8"))
    ok &= sa.get("status") == "finished"
    lines.append(f"status {sa.get('status')}, resumes "
                 f"{[r['from_step'] for r in (sa.get('snapshots') or {}).get('resumes', [])]}")
    return ok, lines


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True, help="scratch folder (runs and logs go here)")
    p.add_argument("--only", choices=["ddqn", "ppo"], default=None)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--kills", type=int, default=2, help="hard kills per killed run (default 2)")
    p.add_argument("--wait", type=float, default=4.0, help="seconds after a snapshot before the kill")
    p.add_argument("--extra", default="", help="extra trainer flags for all runs, space-separated, e.g. "
                                               "\"--reward shaped\"")
    a = p.parse_args(argv)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    dev = a.device
    if dev == "auto":
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    extra = ["--device", dev] + (["--deterministic"] if dev == "cuda" else []) + a.extra.split()
    plan = [("ddqn", "train_baseline_ddqn.py", DDQN, DDQN_SNAP), ("ppo", "train_ppo.py", PPO, PPO_SNAP)]
    all_ok = True
    for name, script, args, every in plan:
        if a.only and a.only != name:
            continue
        base = [sys.executable, str(SCRIPTS / script)]
        dirs = {k: out / f"{name}_{k}" for k in ("ref", "snap", "killed")}
        for d in dirs.values():
            if d.exists():
                import shutil
                shutil.rmtree(d)
        t0 = time.time()
        procs = [subprocess.Popen(base + ["--out", str(dirs["ref"])] + args + extra,
                                  stdout=open(out / f"{name}_ref.log", "w"), stderr=subprocess.STDOUT),
                 subprocess.Popen(base + ["--out", str(dirs["snap"])] + args + extra + ["--snapshot-every", str(every)],
                                  stdout=open(out / f"{name}_snap.log", "w"), stderr=subprocess.STDOUT)]
        notes = run_killed(base + ["--out", str(dirs["killed"])] + args + extra + ["--snapshot-every", str(every)],
                           dirs["killed"], a.kills, a.wait, out)
        for pr in procs:
            pr.wait()
        print(f"== {name} ({dev}, {time.time() - t0:.0f} s): " + "; ".join(notes))
        for k in ("snap", "killed"):
            ok, lines = compare(dirs["ref"], dirs[k])
            all_ok &= ok
            print(f"   {k:6s} vs ref: {'PASS' if ok else 'FAIL'}  " + " | ".join(lines))
    print("resume_check:", "ALL PASS" if all_ok else "FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
