"""Collect ordinary play on 1-1, learn the cell model, solve it by value iteration, act on the solution.

    python public/project/scripts/train_cell_solver.py --out <dir> --cells medium --seed 0

Same env, 2 actions, frame skip 4, default reward and 1,000,000 agent steps as the DDQN runs; no
emulator save states. Training skips the grayscale/resize/stack wrappers (nothing looks at pixels);
evaluation uses the project's evaluator on the full env stack, unchanged.

- Acting in training: epsilon-greedy (linear 1.0 -> 0.05 over the first 100k steps) on the solved values.
  In a cell with exactly one untried action, the greedy branch takes it (CellTable.explore_action).
- Every --solve-every steps (50k): value iteration (gamma 0.9, warm start, max change < 1e-3), then
  10 evaluation episodes (eval seed 1000, eps 0.05, mixed starts 0..30, 2,000-step cap).
- Evaluation policy: greedy over the tried actions of the cell; in a cell with no tried action, the
  same from the next coarser table (built from the same steps: fine -> medium -> coarse), else right+A.
- Score: mean max_x over the last 3 evaluations (summary.json eval.final.aggregate.max_x_mean).
- Snapshot: the first episode end after each solve (the emulator state is not saved), so a relaunch
  with the same --out continues bit-identically. <out>/STOP: the episode runs to its end, snapshot, exit 0.

Writes metrics.csv (one row per episode), eval.csv (one per evaluation episode), solve.csv (one per
solve: cells, next-cell statistics, planned against real value, unseen rates), summary.json, table_final.npz.

solve.csv, planned against real: plan_start is V(start cell); real_start is the discounted return of
one unperturbed greedy episode. With gamma 0.9 both see only the first ~20 steps, so plan_gap_mean /
plan_abs_gap_mean compare V with the real discounted return at EVERY step of that episode
(gap = planned - real, over steps whose own-size cell is known).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import action_set

from baseline_ddqn.env import ACTIONS, SkipFrame
from mario_common import EVAL_COLUMNS, MetricsWriter, aggregate, evaluate
from mario_common.cpu import keep_on_fast_cores, set_torch_threads
from mario_common.episode_stats import EPISODE_STAT_COLUMNS, EpisodeTracker
from mario_common.hacking import flag_run
from mario_common.run_io import git_commit, should_stop, utc_now, versions, write_summary
from mario_common.snapshot import (SnapshotWriter, check_config, clear_stale_logs, config_hash, decide_resume,
                                   fsync_path, remove_snapshots, trajectory_config, truncate_logs)
from shaping.rewards import make_shaped_env

from .cells import FALLBACK, SIZES, keys_for
from .table import DEFAULT_ACTION, N_ACTIONS, CellTable

METRIC_COLUMNS = ["episode", "steps", "return", "length", "max_x", "flag_get", "epsilon", "cells",
                  "wall_time", "end_reason", *EPISODE_STAT_COLUMNS]
SOLVE_COLUMNS = ["train_step", "sweeps", "delta", "cells", "pairs", "visits", "next_distinct",
                 "next_entropy_bits", "visit_share_min10", "next_distinct_min10", "next_entropy_bits_min10",
                 "plan_start", "real_start", "plan_gap_mean", "plan_abs_gap_mean", "greedy_max_x",
                 "eval_unseen_cell_rate", "eval_untried_action_rate", "eval_max_x_mean", "solve_s"]
LOGS = {"metrics.csv": METRIC_COLUMNS, "eval.csv": ["train_step", *EVAL_COLUMNS], "solve.csv": SOLVE_COLUMNS}
FINAL_EVAL_POINTS = 3
EVAL_PROTOCOL = {"seed": 1000, "eps": 0.05, "random_start_max": 30, "start_mode": "mixed",
                 "max_steps_per_episode": 2000}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="cell_solver.train", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=os.environ.get("MARIO_OUT"))
    p.add_argument("--cells", choices=SIZES, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total-steps", type=int, default=1_000_000)
    p.add_argument("--solve-every", type=int, default=50_000, help="solve + evaluate + snapshot period")
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--eps-steps", type=int, default=100_000, help="epsilon falls linearly 1.0 -> 0.05 over N steps")
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--fast-cores", action="store_true", help="Windows: keep the process off the E-cores")
    p.add_argument("--resume", action="store_true",
                   help="continue from <out>/snapshot (also automatic when one exists and the run is unfinished)")
    p.add_argument("--fresh", action="store_true", help="delete <out>/snapshot and start from step 0")
    a = p.parse_args(argv)
    if not a.out:
        p.error("--out is required (or set MARIO_OUT)")
    if a.resume and a.fresh:
        p.error("--resume and --fresh exclude each other")
    return a


def make_ram_env():
    """The project's game without the pixel wrappers: same actions, frame skip and default reward."""
    import gym_super_mario_bros
    from nes_py.wrappers import JoypadSpace

    return SkipFrame(JoypadSpace(gym_super_mario_bros.make("SuperMarioBros-1-1-v0"), ACTIONS), skip=4)


class CellPolicy:
    """The evaluation policy. The evaluator hands it pixels; it ignores them and reads the RAM of self.env."""

    def __init__(self, sizes, tables) -> None:
        self.sizes, self.tables, self.env = sizes, tables, None
        self.calls = self.unseen_cell = self.untried_action = 0

    def make_eval_env(self):
        """make_env_fn for evaluate(): the usual env, plus a handle on it for the RAM."""
        self.env = make_shaped_env(level="1-1", variant="default")
        return self.env

    def __call__(self, obs=None) -> int:
        self.calls += 1
        for i, (key, table) in enumerate(zip(keys_for(self.env.unwrapped.ram, self.sizes), self.tables)):
            action, n_solved = table.greedy(table.index.get(key))
            if i == 0:
                self.unseen_cell += n_solved == 0
                self.untried_action += n_solved < N_ACTIONS
            if action is not None:
                return action
        return DEFAULT_ACTION  # right+A


def plan_check(env, policy: CellPolicy, gamma: float, max_steps: int = 2000) -> dict:
    """One unperturbed greedy episode: planned value against the real discounted return."""
    _, info = env.reset()
    policy.env = env
    table, size = policy.tables[0], policy.sizes[:1]
    planned, rewards, max_x = [], [], int(info["x_pos"])
    for _ in range(max_steps):
        v = table.value(table.index.get(keys_for(env.unwrapped.ram, size)[0]))
        planned.append(np.nan if v is None else v)
        _, r, terminated, truncated, info = env.step(policy())
        rewards.append(r)
        max_x = max(max_x, int(info["x_pos"]))
        if terminated or truncated or info["flag_get"]:
            break
    real, g = np.zeros(len(rewards)), 0.0
    for t in reversed(range(len(rewards))):
        g = real[t] = rewards[t] + gamma * g
    gap = (np.array(planned) - real)[~np.isnan(planned)]
    return {"plan_start": None if np.isnan(planned[0]) else round(planned[0], 4),
            "real_start": round(float(real[0]), 4),
            "plan_gap_mean": round(float(gap.mean()), 4) if gap.size else None,
            "plan_abs_gap_mean": round(float(np.abs(gap).mean()), 4) if gap.size else None,
            "greedy_max_x": max_x}


def save_tables(path: Path, sizes, tables) -> None:
    np.savez(path, **{f"{size}.{k}": v for size, t in zip(sizes, tables) for k, v in t.arrays().items()})
    fsync_path(path)


def load_tables(path: Path, sizes) -> list[CellTable]:
    with np.load(path) as z:
        return [CellTable.from_arrays({k.split(".", 1)[1]: z[k] for k in z.files if k.startswith(size + ".")})
                for size in sizes]


class Trainer:
    def __init__(self, args: argparse.Namespace, out: Path, snap_dir: Path | None) -> None:
        self.args, self.out = args, out
        self.sizes = FALLBACK[args.cells]
        self.tables = [CellTable() for _ in self.sizes]   # [0] acts and is scored; the rest is the fallback
        self.rng = np.random.default_rng(args.seed)
        self.config = trajectory_config(args, exclude=("fast_cores",)) | action_set.config_entry()
        self.hash = config_hash(self.config)
        # everything in `state` is JSON and goes into the snapshot as it is
        self.state = {"step": 0, "episode": 0, "points": [], "episode_rows": [], "started_at": utc_now(),
                      "wall": 0.0, "eval_wall_s": 0.0, "eval_steps": 0, "resumes": [],
                      "totals": {"flag_gets": 0, "first_flag_step": None, "best_return": None, "best_max_x": None}}
        if snap_dir:
            self.load(snap_dir)
        self.snapshot_due = False
        self.t0 = time.perf_counter() - self.state["wall"]
        self.env, self.probe_env = make_ram_env(), make_ram_env()
        self.logs = {name: MetricsWriter(out / name, columns) for name, columns in LOGS.items()}

    # -- snapshot -------------------------------------------------------------------------------
    def save(self) -> None:
        """Only at an episode end."""
        self.state["wall"] = time.perf_counter() - self.t0
        with SnapshotWriter(self.out, self.state["step"]) as w:
            save_tables(w.dir / "tables.npz", self.sizes, self.tables)
            path = w.dir / "state.json"
            path.write_text(json.dumps({"state": self.state, "rng": self.rng.bit_generator.state,
                                        "config": self.config, "hash": self.hash,
                                        "log_bytes": {k: f.nbytes() for k, f in self.logs.items()}}), encoding="utf-8")
            fsync_path(path)
            w.commit({"git": git_commit().get("commit")})

    def load(self, snap_dir: Path) -> None:
        s = json.loads((snap_dir / "state.json").read_text(encoding="utf-8"))
        check_config(s["config"], self.config, s["hash"], self.hash, snap_dir)
        self.state = s["state"]
        self.rng.bit_generator.state = s["rng"]
        self.tables = load_tables(snap_dir / "tables.npz", self.sizes)
        truncate_logs(self.out, s["log_bytes"])
        self.state["resumes"].append({"at": utc_now(), "from_step": self.state["step"]})
        print(f"[cell_solver] RESUME at step {self.state['step']}, episode {self.state['episode']}", flush=True)

    # -- solve + evaluate -----------------------------------------------------------------------
    def solve_and_evaluate(self) -> None:
        a, st, step = self.args, self.state, self.state["step"]
        t = time.perf_counter()
        solved = [table.solve(a.gamma) for table in self.tables][0]
        solve_s = time.perf_counter() - t
        plan = plan_check(self.probe_env, CellPolicy(self.sizes, self.tables), a.gamma)
        policy = CellPolicy(self.sizes, self.tables)
        res = evaluate(policy, make_env_fn=policy.make_eval_env, episodes=a.eval_episodes, **EVAL_PROTOCOL)
        agg = res["aggregate"]
        self.logs["eval.csv"].write_many({"train_step": step, **r} for r in res["rows"])
        row = {"train_step": step, **solved, **self.tables[0].stats(), **plan,
               "eval_unseen_cell_rate": round(policy.unseen_cell / max(policy.calls, 1), 5),
               "eval_untried_action_rate": round(policy.untried_action / max(policy.calls, 1), 5),
               "eval_max_x_mean": agg["max_x_mean"], "solve_s": round(solve_s, 2)}
        self.logs["solve.csv"].write(row)
        st["points"].append({"train_step": step, "aggregate": agg, "solve": row, "rows": res["rows"]})
        st["eval_wall_s"] += res["wall_time_s"]
        st["eval_steps"] += res["steps"]
        print(f"eval @ {step:7d} | max_x mean {agg['max_x_mean']:7.1f} max {agg['max_x_max']:5d} | flags "
              f"{agg['completion_rate']:.2f} | cells {row['cells']} | next cells {row['next_distinct']} / "
              f"{row['next_entropy_bits']} bits | unseen cell {row['eval_unseen_cell_rate']:.3f} | "
              f"{solved['sweeps']} sweeps {solve_s:.1f} s | {step / (time.perf_counter() - self.t0):.0f} steps/s",
              flush=True)

    # -- main loop ------------------------------------------------------------------------------
    def epsilon(self) -> float:
        return max(0.05, 1.0 - 0.95 * self.state["step"] / self.args.eps_steps)

    def episode(self) -> None:
        a, st, env, tables = self.args, self.state, self.env, self.tables
        _, info = env.reset()
        tracker = EpisodeTracker()
        tracker.begin(info)
        ep_return, ep_len, max_x, flag, end = 0.0, 0, int(info["x_pos"]), False, None
        cells = [t.cell(k) for t, k in zip(tables, keys_for(env.unwrapped.ram, self.sizes))]
        while end is None:
            action = tables[0].explore_action(cells[0], self.epsilon(), self.rng)
            _, reward, terminated, truncated, info = env.step(action)
            st["step"] += 1
            tracker.step(action, info)
            ep_return += reward
            ep_len += 1
            max_x = max(max_x, int(info["x_pos"]))
            flag = flag or bool(info["flag_get"])
            if terminated or flag:
                nxt = [None] * len(tables)
            else:
                nxt = [t.cell(k) for t, k in zip(tables, keys_for(env.unwrapped.ram, self.sizes))]
            for t, s, s2 in zip(tables, cells, nxt):
                t.add(s, action, reward, s2)
            cells = nxt
            if st["step"] % a.solve_every == 0 or st["step"] == a.total_steps:
                self.solve_and_evaluate()
                self.write("running")
                self.snapshot_due = True
            if flag:
                end = "flag"
            elif terminated:
                end = "terminated"
            elif truncated:
                end = "truncated"
            elif st["step"] >= a.total_steps:
                end = "total_steps"
        row = {"episode": st["episode"], "steps": st["step"], "return": round(ep_return, 4), "length": ep_len,
               "max_x": max_x, "flag_get": int(flag), "epsilon": f"{self.epsilon():.6f}",
               "cells": tables[0].n_cells, "wall_time": f"{time.perf_counter() - self.t0:.2f}", "end_reason": end,
               **tracker.stats(ep_return, max_x=max_x, flag_get=flag, end_reason=end, length=ep_len)}
        self.logs["metrics.csv"].write(row)
        st["episode_rows"].append(row)
        st["episode"] += 1
        tot = st["totals"]
        tot["flag_gets"] += int(flag)
        if flag and tot["first_flag_step"] is None:
            tot["first_flag_step"] = st["step"]
        tot["best_return"] = ep_return if tot["best_return"] is None else max(tot["best_return"], ep_return)
        tot["best_max_x"] = max(tot["best_max_x"] or 0, max_x)

    def run(self) -> str:
        """Returns "finished" or "stopped"."""
        while self.state["step"] < self.args.total_steps:
            self.episode()
            if self.state["step"] >= self.args.total_steps:
                break
            stop = should_stop(self.out)
            if stop or self.snapshot_due:
                self.save()
                self.snapshot_due = False
            if stop:
                return "stopped"
        return "finished"

    def write(self, status: str, stop_reason: str | None = None) -> None:
        """summary.json"""
        st, a = self.state, self.args
        wall = time.perf_counter() - self.t0
        points = st["points"]
        last = points[-FINAL_EVAL_POINTS:]

        def first(cond):
            return next((p["train_step"] for p in points if cond(p["aggregate"])), None)

        write_summary(self.out, {
            "run_name": f"cells_{a.cells}_1-1_s{a.seed}", "algo": "cell model + value iteration",
            "status": status, "stop_reason": stop_reason, "started_at": st["started_at"], "updated_at": utc_now(),
            "config": {"run": self.config, "config_hash": self.hash, "fallback": [*self.sizes, "right+A"],
                       "env": {"id": "SuperMarioBros-1-1-v0", "actions": ACTIONS, "skip": 4,
                               "reward": "gym-super-mario-bros 9.1.0 default"},
                       "note": "cells hold the absolute x position: level-specific by construction"},
            "git": git_commit(), "versions": versions(), "device": {"type": "cpu"}, "output_dir": str(self.out),
            "job": {k: os.environ[k] for k in ("MARIO_JOB", "MARIO_RUN_ID") if os.environ.get(k)},
            "totals": {"steps": st["step"], "episodes": st["episode"], **st["totals"], "wall_time_s": round(wall, 2),
                       "steps_per_s": round(st["step"] / wall, 1), "eval_wall_time_s": round(st["eval_wall_s"], 2),
                       "eval_steps": st["eval_steps"]},
            "resumes": st["resumes"],
            "cells": points[-1]["solve"] if points else None,
            "eval": {"protocol": {**EVAL_PROTOCOL, "episodes": a.eval_episodes, "level": "1-1"},
                     "n_points": len(points),
                     "points": [{k: v for k, v in p.items() if k != "rows"} for p in points],
                     "final": {"rule": f"pooled episodes of the last {FINAL_EVAL_POINTS} eval points",
                               "train_steps": [p["train_step"] for p in last],
                               "aggregate": aggregate([r for p in last for r in p["rows"]])},
                     "first_step_max_x_mean_ge_1000": first(lambda g: g["max_x_mean"] >= 1000),
                     "first_step_eval_flag": first(lambda g: g["completion_rate"] > 0)},
            "hacking": flag_run(st["episode_rows"])})

    def close(self) -> None:
        self.env.close()
        self.probe_env.close()
        for f in self.logs.values():
            f.close()


def main(argv=None) -> int:
    args = parse_args(argv)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    mode, snap_dir = decide_resume(out, args)
    if mode == "finished":
        print(f"[cell_solver] {out} is already finished; nothing to do", flush=True)
        return 0
    if mode == "fresh":
        clear_stale_logs(out, LOGS)
    if args.fast_cores:
        keep_on_fast_cores()
    set_torch_threads(1)  # torch only resizes the evaluator's frames here
    trainer = Trainer(args, out, snap_dir)
    try:
        trainer.write("running")
        status = trainer.run()
        if status == "finished":
            save_tables(out / "table_final.npz", trainer.sizes, trainer.tables)
        trainer.write(status, "total_steps" if status == "finished" else "stop_file")
        if status == "finished":
            remove_snapshots(out)
        print(f"[cell_solver] {status} at step {trainer.state['step']} -> {out}", flush=True)
    except BaseException as exc:
        trainer.write("failed", f"{type(exc).__name__}: {exc}")
        raise
    finally:
        trainer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
