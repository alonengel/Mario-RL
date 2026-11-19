"""Evaluate the non-learning baselines (random, always_right, always_right_jump) on Mario.

    python -m baseline_ddqn.evaluate_baselines --out <dir> [--policy all] [--episodes 30]
        [--level 1-1] [--seed 0] [--max-steps-per-episode 2000]

For the compute node (no `-m` allowed) use the wrapper script:
    python public/project/scripts/eval_baselines.py --out {out} ...

The env is env.make_env() with the same arguments the DDQN uses, so actions, frame skip,
observations and reward are identical. Each policy gets a fresh env, reset once with --seed and
then without a seed (like train.py); the random policy's RNG is seeded with --seed too.

Follows the node rules (same as train.py):
- writes ONLY under --out (default: env MARIO_OUT): metrics.csv and summary.json
- metrics.csv: one row per episode, flushed as it goes; summary.json is rewritten at the end
  (also after a STOP or a crash, with "status" saying which)
- a file named STOP in the output folder ends the run cleanly (checked every --stop-check-every
  steps and between episodes); the partial episode is logged with end_reason "stop_file"
- no network, no subprocesses, no pip
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .baselines import POLICIES, make_policy
from .env import ACTIONS, make_env
from .train import git_commit, versions

METRIC_COLUMNS = [
    "episode", "policy", "seed", "return", "length", "max_x", "flag_get", "end_reason", "wall_time",
]


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="baseline_ddqn.evaluate_baselines", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=os.environ.get("MARIO_OUT"),
                   help="output folder (default: env MARIO_OUT). Everything is written here.")
    p.add_argument("--policy", choices=[*POLICIES, "all"], default="all")
    p.add_argument("--episodes", type=int, default=30, help="episodes per policy")
    p.add_argument("--level", default="1-1", help="world-stage, e.g. 1-1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps-per-episode", type=int, default=2000,
                   help="cap on agent steps per episode (0 = no cap)")
    p.add_argument("--resize-backend", choices=["torch", "cv2"], default="torch")
    p.add_argument("--stop-check-every", type=int, default=50, help="look for <out>/STOP every N steps")
    p.add_argument("--print-every", type=int, default=1, help="print a line every N episodes (0 = quiet)")
    a = p.parse_args(argv)
    if not a.out:
        p.error("--out is required (or set MARIO_OUT)")
    if a.episodes < 1:
        p.error("--episodes must be >= 1")
    return a


def summarize(rows: list[dict]) -> dict:
    """Per-policy statistics over the completed episodes (a stop_file episode is excluded)."""
    done = [r for r in rows if r["end_reason"] != "stop_file"]
    if not done:
        return {"n_episodes": 0}
    ret = [r["return"] for r in done]
    mx = [r["max_x"] for r in done]
    ln = [r["length"] for r in done]
    reasons: dict[str, int] = {}
    for r in done:
        reasons[r["end_reason"]] = reasons.get(r["end_reason"], 0) + 1
    return {
        "n_episodes": len(done),
        "return_mean": round(statistics.fmean(ret), 4),
        "return_std": round(statistics.pstdev(ret), 4),  # population std over episodes
        "return_median": round(statistics.median(ret), 4),
        "return_min": round(min(ret), 4),
        "return_max": round(max(ret), 4),
        "max_x_mean": round(statistics.fmean(mx), 2),
        "max_x_std": round(statistics.pstdev(mx), 2),
        "max_x_max": max(mx),
        "completion_rate": round(sum(r["flag_get"] for r in done) / len(done), 4),
        "length_mean": round(statistics.fmean(ln), 2),
        "end_reasons": reasons,
        "distinct_episodes": len({(r["return"], r["length"], r["max_x"]) for r in done}),
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    stop_file = out / "STOP"
    t_start = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    random.seed(args.seed)
    np.random.seed(args.seed)

    policies = list(POLICIES) if args.policy == "all" else [args.policy]
    run_name = f"baselines_{args.level}_s{args.seed}"
    summary = {
        "run_name": run_name,
        "algo": "non-learning baselines",
        "status": "running",
        "started_at": started_at,
        "config": {"run": {k: v for k, v in vars(args).items() if k != "out"},
                   "policies": policies,
                   "env": {"id": f"SuperMarioBros-{args.level}-v0", "actions": ACTIONS, "skip": 4,
                           "grayscale": True, "resize": 84, "stack": 4,
                           "resize_backend": args.resize_backend,
                           "reward": "gym-super-mario-bros 9.1.0 default"}},
        "git": git_commit(),
        "job": {k: os.environ.get(k) for k in ("MARIO_JOB", "MARIO_RUN_ID") if os.environ.get(k)},
        "versions": versions(),
        "output_dir": str(out),
        "notes": ("always_right and always_right_jump are deterministic and the emulator is "
                  "deterministic, so their episodes are expected to be identical (std 0); "
                  "see 'distinct_episodes'."),
    }
    print(f"[baselines] {run_name}  policies={policies}  out={out}  git={summary['git'].get('commit')}",
          flush=True)

    status, stop_reason = "finished", "episodes_done"
    per_policy: dict[str, dict] = {}
    rows_by_policy: dict[str, list[dict]] = {p: [] for p in policies}
    metrics_f = open(out / "metrics.csv", "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(metrics_f, fieldnames=METRIC_COLUMNS)
    writer.writeheader()
    metrics_f.flush()
    total_steps = 0

    try:
        for name in policies:
            if status == "stopped":
                break
            policy = make_policy(name, seed=args.seed)
            env = make_env(level=args.level, seed=args.seed, resize_backend=args.resize_backend)
            t_policy = time.perf_counter()
            try:
                obs, info = env.reset(seed=args.seed)
                for episode in range(args.episodes):
                    if episode > 0:
                        obs, info = env.reset()
                    policy.reset()
                    ep_return, ep_len, max_x, flag = 0.0, 0, int(info.get("x_pos", 0)), False
                    end_reason = None
                    while True:
                        obs, reward, terminated, truncated, info = env.step(policy.act(obs))
                        ep_return += float(reward)
                        ep_len += 1
                        total_steps += 1
                        max_x = max(max_x, int(info.get("x_pos", 0)))
                        flag = flag or bool(info.get("flag_get", False))
                        # same end conditions as train.py
                        if terminated:
                            end_reason = "flag" if flag else "terminated"
                        elif truncated:
                            end_reason = "truncated"
                        elif flag:
                            end_reason = "flag"
                        elif args.max_steps_per_episode and ep_len >= args.max_steps_per_episode:
                            end_reason = "max_steps"
                        elif ep_len % args.stop_check_every == 0 and stop_file.exists():
                            end_reason, status, stop_reason = "stop_file", "stopped", "stop_file"
                        if end_reason:
                            break
                    row = {"episode": episode, "policy": name, "seed": args.seed,
                           "return": round(ep_return, 4), "length": ep_len, "max_x": max_x,
                           "flag_get": int(flag), "end_reason": end_reason,
                           "wall_time": f"{time.perf_counter() - t_start:.2f}"}
                    writer.writerow(row)
                    metrics_f.flush()
                    rows_by_policy[name].append(row)
                    if args.print_every and (episode % args.print_every == 0 or end_reason == "stop_file"):
                        print(f"{name:>17} ep {episode:3d} | return {ep_return:8.2f} | len {ep_len:5d} "
                              f"| max_x {max_x:5d} | flag {int(flag)} | {row['wall_time']} s | {end_reason}",
                              flush=True)
                    if status == "stopped":
                        break
                    if stop_file.exists():  # also between episodes
                        status, stop_reason = "stopped", "stop_file"
                        break
            finally:
                env.close()
                per_policy[name] = summarize(rows_by_policy[name])
                per_policy[name]["wall_time_s"] = round(time.perf_counter() - t_policy, 2)
    except BaseException as exc:  # record, then re-raise (non-zero exit)
        status, stop_reason = "failed", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        metrics_f.close()
        wall = time.perf_counter() - t_start
        summary.update(status=status, stop_reason=stop_reason, policies=per_policy,
                       totals={"steps": total_steps, "wall_time_s": round(wall, 2),
                               "steps_per_s": round(total_steps / wall, 1) if wall > 0 else None},
                       finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       files=sorted({p.name for p in out.iterdir() if p.is_file()} | {"summary.json"}))
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        for name, s in per_policy.items():
            if s.get("n_episodes"):
                print(f"[baselines] {name:>17}: return {s['return_mean']:.2f} +- {s['return_std']:.2f} "
                      f"| max_x mean {s['max_x_mean']:.1f} max {s['max_x_max']} "
                      f"| completion {s['completion_rate']:.2f} | len {s['length_mean']:.1f} "
                      f"| n {s['n_episodes']} | distinct {s['distinct_episodes']}", flush=True)
        print(f"[baselines] {status} ({stop_reason}): {total_steps} steps, {wall:.1f} s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
