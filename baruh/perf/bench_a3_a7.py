"""Performance verification of branch baruh/perf-a3-a7 against its base d855fff (A3, A7, A1/A2).

OLD = a pristine copy of d855fff's public/project/src (any folder, passed as --old-src).
NEW = this worktree's public/project/src (default --new-src). Every sub-command prints the
__file__ of the modules it imported, so it is visible which tree was measured.

Sub-commands (each one process, <= ~2 min, light enough to run next to trainings):

  env   Lock-step env.step timing in ONE process: OLD torch, OLD cv2, NEW torch, NEW cv2 envs, same
        level/seed/action sequence, steps interleaved per agent step (load hits every variant
        equally). Also checks NEW torch obs == OLD torch obs bit-for-bit (A3a must be exact).
          python bench_a3_a7.py env --old-src OLD --steps 2000 --level 1-1 --seed 0

  ddqn  Runs baseline_ddqn.train as a subprocess with PYTHONPATH=<src> and reports agent steps/s
        after burn-in, from metrics.csv (per-episode steps + wall_time).
          python bench_a3_a7.py ddqn --src SRC --out DIR [--burnin 500 --total-steps 3500] [-- extra args]

  ppo   Builds ppo_sb3.train.build_vec_env (8 SubprocVecEnv workers, the real factory) or a
        gymnasium AsyncVectorEnv control, steps it, then reads per-process working set / private
        commit and whether torch DLLs are mapped into each worker (PowerShell, no psutil needed).
          python bench_a3_a7.py ppo --backend cv2 --vec sb3

Exact runs of the 2026-11-21 verification (PYTHONPATH=<worktree>/public/project/src, cu126 venv,
OLD = scratchpad copy of d855fff; other agents' evals / PPO tests were running = UNDER LOAD):
  env  --steps 2000 --level 1-1 --seed 0 ; env --steps 1000 --level 1-1 --seed 1|2 ; env --steps 1000 --level 1-2 --seed 0
  ddqn in this order (burnin 500, total 3500, seed 0, cuda): OLD, NEW, NEW --torch-threads 1, OLD, NEW,
       NEW --fast-cores, OLD, NEW     (e.g. ddqn --src OLD --out D ;  ddqn --src NEW --out D -- --fast-cores)
  ppo  --vec sb3|gym --backend torch|cv2, and again with OPENBLAS_NUM_THREADS=1 (gym cv2, sb3 cv2)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NEW_SRC = HERE.parents[1] / "public" / "project" / "src"
PKGS = ("baseline_ddqn", "mario_common", "shaping", "ppo_sb3", "generalization")


def _load_env_module(src: str):
    """Import baseline_ddqn.env from `src`, then drop it from sys.modules so another tree can load."""
    for k in list(sys.modules):
        if k.split(".")[0] in PKGS:
            del sys.modules[k]
    sys.path.insert(0, src)
    try:
        import baseline_ddqn.env as E
    finally:
        sys.path.remove(src)
    for k in list(sys.modules):
        if k.split(".")[0] in PKGS:
            del sys.modules[k]
    return E


def cmd_env(a) -> None:
    old = _load_env_module(a.old_src)
    new = _load_env_module(a.new_src)
    print("OLD env:", old.__file__)
    print("NEW env:", new.__file__)
    envs = {
        "OLD torch": old.make_env(a.level, seed=a.seed, resize_backend="torch"),
        "OLD cv2": old.make_env(a.level, seed=a.seed, resize_backend="cv2"),
        "NEW torch": new.make_env(a.level, seed=a.seed, resize_backend="torch"),
        "NEW cv2": new.make_env(a.level, seed=a.seed, resize_backend="cv2"),
    }
    obs = {k: e.reset(seed=a.seed)[0] for k, e in envs.items()}
    rng = np.random.default_rng(a.seed)
    t = {k: [] for k in envs}
    mism = {"NEW torch vs OLD torch": 0, "NEW cv2 vs OLD cv2": 0}
    desync = 0
    keys = list(envs)
    for i in range(a.steps):
        action = int(rng.integers(2))
        done = {}
        order = keys if i % 2 == 0 else keys[::-1]  # alternate order: no fixed cache/first-mover bias
        for k in order:
            t0 = time.perf_counter()
            obs[k], _, term, trunc, _ = envs[k].step(action)
            t[k].append(time.perf_counter() - t0)
            done[k] = term or trunc
        desync += len(set(done.values())) > 1
        mism["NEW torch vs OLD torch"] += int(not np.array_equal(obs["NEW torch"], obs["OLD torch"]))
        mism["NEW cv2 vs OLD cv2"] += int(not np.array_equal(obs["NEW cv2"], obs["OLD cv2"]))
        if done["OLD torch"]:
            for k, e in envs.items():
                obs[k] = e.reset()[0]
    print(f"\n{a.steps} lock-step agent steps, level {a.level}, seed {a.seed}, desyncs {desync}, "
          f"obs mismatches {mism}  (UNDER LOAD)")
    ref_med = float(np.median(t["OLD torch"])) * 1e3
    ref_sps = len(t["OLD torch"]) / sum(t["OLD torch"])
    res = {}
    print(f"{'variant':10s} {'mean ms':>8s} {'median ms':>9s} {'p90 ms':>7s} {'steps/s':>8s} {'med x OLD':>9s} {'sps x OLD':>9s}")
    for k, v in t.items():
        v = np.asarray(v) * 1e3
        sps = len(v) / (v.sum() / 1e3)
        res[k] = {"mean_ms": float(v.mean()), "median_ms": float(np.median(v)),
                  "p90_ms": float(np.percentile(v, 90)), "steps_per_s": sps}
        print(f"{k:10s} {v.mean():8.2f} {np.median(v):9.2f} {np.percentile(v, 90):7.2f} {sps:8.1f} "
              f"{ref_med / np.median(v):9.2f} {sps / ref_sps:9.2f}")
    if a.json:
        Path(a.json).write_text(json.dumps({"level": a.level, "seed": a.seed, "steps": a.steps,
                                            "desync": desync, "mismatch": mism, "res": res}, indent=1))
    for e in envs.values():
        e.close()


def ddqn_sps(out: Path, burnin: int) -> dict:
    rows = list(csv.DictReader(open(out / "metrics.csv", encoding="utf-8")))
    post = [r for r in rows if int(r["steps"]) >= burnin]
    first, last = post[0], post[-1]
    steps = int(last["steps"]) - int(first["steps"])
    wall = float(last["wall_time"]) - float(first["wall_time"])
    return {"episodes": len(rows), "window_steps": steps, "window_s": round(wall, 2),
            "steps_per_s": round(steps / wall, 1), "total_wall_s": float(rows[-1]["wall_time"])}


def cmd_ddqn(a, extra) -> None:
    env = dict(os.environ, PYTHONPATH=a.src, PYTHONUNBUFFERED="1")
    probe = subprocess.run([sys.executable, "-c", "import baseline_ddqn.train as t, baseline_ddqn.agent as g;"
                            "print(t.__file__); print(g.__file__)"], env=env, capture_output=True, text=True)
    print("imports:", probe.stdout.strip().replace("\n", " | "), probe.stderr.strip()[-300:])
    out = Path(a.out)
    cmd = [sys.executable, "-m", "baseline_ddqn.train", "--out", str(out), "--device", "cuda",
           "--seed", str(a.seed), "--level", a.level, "--burnin", str(a.burnin),
           "--total-steps", str(a.total_steps), "--print-every", "1000", "--save-every", "0", *extra]
    print("cmd:", " ".join(cmd))
    t0 = time.perf_counter()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-3000:])
        raise SystemExit(r.returncode)
    res = ddqn_sps(out, a.burnin)
    res["process_s"] = round(time.perf_counter() - t0, 1)
    res["extra"] = extra
    print("RESULT", json.dumps(res))


# --- PPO workers ------------------------------------------------------------------------------
def _gym_factory(backend: str, seed: int):
    from baseline_ddqn.env import make_env  # NEW tree via PYTHONPATH
    return make_env("1-1", seed=seed, resize_backend=backend)


def _proc_info(pids: list[int]) -> dict:
    ps = ("$ids=@(" + ",".join(map(str, pids)) + "); foreach($i in $ids){ $p=Get-Process -Id $i; "
          "$t=@($p.Modules | Where-Object { $_.ModuleName -match '^(torch_cpu|c10|torch_python)\\.dll$' }).Count; "
          "\"$i $($p.WorkingSet64) $($p.PrivateMemorySize64) $t\" }")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    info = {}
    for line in r.stdout.strip().splitlines():
        parts = line.split()
        if len(parts) != 4:  # process gone or access denied
            continue
        pid, ws, priv, ntorch = parts
        info[int(pid)] = {"ws_mb": int(ws) / 2**20, "commit_mb": int(priv) / 2**20, "torch_dlls": int(ntorch)}
    return info


def _children(pid: int) -> list[int]:
    """All descendants of pid (a venv python.exe is a launcher whose child is the real interpreter)."""
    ps = "Get-CimInstance Win32_Process | ForEach-Object { \"$($_.ProcessId) $($_.ParentProcessId)\" }"
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    parent = {}
    for line in r.stdout.strip().splitlines():
        c, par = line.split()
        parent[int(c)] = int(par)
    out, frontier = [], [pid]
    while frontier:
        f = frontier.pop()
        kids = [c for c, par in parent.items() if par == f and c != f]
        out += kids
        frontier += kids
    return out


def cmd_ppo(a) -> None:
    import functools
    n = a.n_envs
    if a.vec == "sb3":
        from types import SimpleNamespace

        import ppo_sb3.train as T
        print("ppo_sb3.train:", T.__file__)
        args = SimpleNamespace(seed=0, level="1-1", n_envs=n, resize_backend=a.backend, worker_threads=1,
                               fast_cores=False, vec_env="subproc", reward_scale=1.0)
        venv = T.build_vec_env(args)
        venv.reset()
        for _ in range(a.steps):
            venv.step(np.ones(n, dtype=np.int64))
    else:
        from gymnasium.vector import AsyncVectorEnv
        import baseline_ddqn.env as E
        print("baseline_ddqn.env:", E.__file__)
        venv = AsyncVectorEnv([functools.partial(_gym_factory, a.backend, i) for i in range(n)], context="spawn")
        venv.reset(seed=0)
        for _ in range(a.steps):
            venv.step(np.ones(n, dtype=np.int64))
    me = os.getpid()
    kids = _children(me)
    info = _proc_info([me] + kids)
    workers = [info[p] for p in kids if p in info and info[p]["ws_mb"] > 50]  # skip venv launchers/conhost
    print(f"\nPPO worker check (UNDER LOAD): vec={a.vec} backend={a.backend} n_envs={n} workers found={len(workers)}")
    print(f"main pid {me}: ws {info[me]['ws_mb']:.0f} MB, commit {info[me]['commit_mb']:.0f} MB, "
          f"torch dlls {info[me]['torch_dlls']}, torch in sys.modules {'torch' in sys.modules}")
    for p in kids:
        if p in info:
            i = info[p]
            if i["ws_mb"] <= 50:
                continue
            print(f"  worker {p}: ws {i['ws_mb']:.0f} MB, commit {i['commit_mb']:.0f} MB, torch dlls {i['torch_dlls']}")
    ws = [w["ws_mb"] for w in workers]
    cm = [w["commit_mb"] for w in workers]
    tw = sum(w["torch_dlls"] > 0 for w in workers)
    print(f"workers: median ws {np.median(ws):.0f} MB, median commit {np.median(cm):.0f} MB, "
          f"total commit {sum(cm):.0f} MB, workers with torch loaded {tw}/{len(workers)}")
    print("RESULT", json.dumps({"vec": a.vec, "backend": a.backend, "main": info[me], "worker_ws_median": np.median(ws),
                                "worker_commit_median": np.median(cm), "worker_commit_total": sum(cm),
                                "workers_with_torch": tw, "n_workers": len(workers)}))
    venv.close()


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("env")
    e.add_argument("--old-src", required=True)
    e.add_argument("--new-src", default=str(NEW_SRC))
    e.add_argument("--steps", type=int, default=2000)
    e.add_argument("--level", default="1-1")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--json", default=None)
    d = sub.add_parser("ddqn")
    d.add_argument("--src", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--level", default="1-1")
    d.add_argument("--burnin", type=int, default=500)
    d.add_argument("--total-steps", type=int, default=3500)
    q = sub.add_parser("ppo")
    q.add_argument("--backend", choices=["torch", "cv2"], default="cv2")
    q.add_argument("--vec", choices=["sb3", "gym"], default="sb3")
    q.add_argument("--n-envs", type=int, default=8)
    q.add_argument("--steps", type=int, default=50)
    a, extra = p.parse_known_args()
    if a.cmd == "env":
        cmd_env(a)
    elif a.cmd == "ddqn":
        cmd_ddqn(a, [x for x in extra if x != "--"])
    else:
        cmd_ppo(a)


if __name__ == "__main__":
    main()
