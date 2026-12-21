"""B5 training: ordinary play on 1-1, frame -> ids (front-end), counts in CellTable, one of four algorithms.

    python public/project/scripts/train_embed_tabular.py --out <dir> --frontend downscale:12,16,8 \
        --algo vi --seed 0

Same env stack as every pixel agent (baseline_ddqn.env.make_env: 2 actions, skip 4, grey 84x84, stack 4,
default reward), 1,000,000 agent steps, no save states. The policy keys only on the observation.
- Every --solve-every steps (50k): the algorithm's evaluation solution (vi/mbie: value iteration), then
  --eval-episodes episodes with eval seed --eval-seed (2000 = the selection seed; the final scoring with
  seed 1000 is done once, later, by the master-table scorer), eps 0.05, mixed starts 0..30, 2,000-step cap.
- Evaluation policy: greedy over the tried actions of the fine id; unseen -> medium -> coarse -> right+A.
- Snapshot at the first episode end after each evaluation (B4's mechanism); <out>/STOP stops cleanly.
Writes metrics.csv, eval.csv, solve.csv (ids, next-id spread, unseen rates), summary.json, table_final.npz.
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

from baseline_ddqn.env import ACTIONS, make_env
from cell_solver.table import DEFAULT_ACTION, N_ACTIONS
from mario_common import EVAL_COLUMNS, MetricsWriter, aggregate, evaluate
from mario_common.cpu import keep_on_fast_cores, set_torch_threads
from mario_common.episode_stats import EPISODE_STAT_COLUMNS, EpisodeTracker
from mario_common.hacking import flag_run
from mario_common.run_io import git_commit, should_stop, utc_now, versions, write_summary
from mario_common.snapshot import (SnapshotWriter, check_config, clear_stale_logs, config_hash, decide_resume,
                                   fsync_path, remove_snapshots, trajectory_config, truncate_logs)

from .frontends import make_frontend, obs_type_of
from .solvers import ALGOS, load_table, make_table

LEVELS = ("fine", "medium", "coarse")
METRIC_COLUMNS = ["episode", "steps", "return", "length", "max_x", "flag_get", "epsilon", "ids",
                  "wall_time", "end_reason", *EPISODE_STAT_COLUMNS]
SOLVE_COLUMNS = ["train_step", "sweeps", "delta", "cells", "pairs", "visits", "next_distinct", "next_entropy_bits",
                 "visit_share_min10", "next_distinct_min10", "next_entropy_bits_min10", "ids_medium", "ids_coarse",
                 "eval_unseen_id_rate", "eval_untried_action_rate", "eval_fallback_rate", "eval_max_x_mean",
                 "solve_s", "frontend_ms"]
LOGS = {"metrics.csv": METRIC_COLUMNS, "eval.csv": ["train_step", *EVAL_COLUMNS], "solve.csv": SOLVE_COLUMNS}
FINAL_EVAL_POINTS = 3


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="embed_tabular.train", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=os.environ.get("MARIO_OUT"))
    p.add_argument("--frontend", required=True, help="downscale:H,W,L | fsq:<file.pt> | dino:<file.npz> | grid | code:<file.pt>")
    p.add_argument("--algo", choices=ALGOS, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total-steps", type=int, default=1_000_000)
    p.add_argument("--solve-every", type=int, default=50_000, help="evaluate + snapshot period")
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--eps-steps", type=int, default=100_000, help="vi/psweep: epsilon 1.0 -> 0.05 over N steps")
    p.add_argument("--glie-c", type=float, default=100.0, help="qlearn: epsilon = c / (c + episodes)")
    p.add_argument("--beta", type=float, default=5.0, help="mbie: bonus beta / sqrt(n)")
    p.add_argument("--optimistic-every", type=int, default=5000, help="mbie: optimistic re-solve period")
    p.add_argument("--backups", type=int, default=10, help="psweep: backups per step")
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--eval-seed", type=int, default=2000)
    p.add_argument("--device", default="cpu", help="front-end device (dino: cuda)")
    p.add_argument("--fast-cores", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--fresh", action="store_true")
    a = p.parse_args(argv)
    if not a.out:
        p.error("--out is required (or set MARIO_OUT)")
    if a.resume and a.fresh:
        p.error("--resume and --fresh exclude each other")
    return a


def algo_kw(a) -> dict:
    return {"beta": a.beta, "vmax": 15.0 / (1 - a.gamma), "optimistic_every": a.optimistic_every,
            "backups": a.backups}


class EmbedPolicy:
    """Evaluation policy: the evaluator hands it the observation; fine id, then the fallbacks."""

    def __init__(self, frontend, tables) -> None:
        self.frontend, self.tables = frontend, tables
        self.calls = self.unseen = self.untried = self.fallback = 0

    def __call__(self, obs) -> int:
        self.calls += 1
        for i, (key, t) in enumerate(zip(self.frontend.keys(obs), self.tables)):
            action, n = t.greedy(t.index.get(key))
            if i == 0:
                self.unseen += n == 0
                self.untried += n < N_ACTIONS
            if action is not None:
                self.fallback += i > 0
                return action
        self.fallback += 1
        return DEFAULT_ACTION  # right+A


def save_tables(path: Path, tables) -> None:
    np.savez(path, **{f"{lv}.{k}": v for lv, t in zip(LEVELS, tables) for k, v in t.arrays().items()})
    fsync_path(path)


def load_tables(path: Path, algo: str, gamma: float, kw: dict):
    with np.load(path) as z:
        return [load_table(algo, {k.split(".", 1)[1]: z[k] for k in z.files if k.startswith(lv + ".")}, gamma, **kw)
                for lv in LEVELS]


class Trainer:
    def __init__(self, args, out: Path, snap_dir: Path | None) -> None:
        self.args, self.out = args, out
        self.kw = algo_kw(args)
        self.tables = [make_table(args.algo, args.gamma, **self.kw) for _ in LEVELS]
        self.frontend = make_frontend(args.frontend, args.device)
        self.rng = np.random.default_rng(args.seed)
        self.config = trajectory_config(args, exclude=("fast_cores", "device")) | action_set.config_entry()
        self.hash = config_hash(self.config)
        self.state = {"step": 0, "episode": 0, "points": [], "episode_rows": [], "started_at": utc_now(),
                      "wall": 0.0, "eval_wall_s": 0.0, "eval_steps": 0, "resumes": [], "frontend_s": 0.0,
                      "frontend_calls": 0,
                      "totals": {"flag_gets": 0, "first_flag_step": None, "best_return": None, "best_max_x": None}}
        if snap_dir:
            self.load(snap_dir)
        self.snapshot_due = False
        self.t0 = time.perf_counter() - self.state["wall"]
        self.env = make_env(level="1-1", obs_type=obs_type_of(self.frontend))
        self.logs = {name: MetricsWriter(out / name, cols) for name, cols in LOGS.items()}

    def save(self) -> None:
        self.state["wall"] = time.perf_counter() - self.t0
        with SnapshotWriter(self.out, self.state["step"]) as w:
            save_tables(w.dir / "tables.npz", self.tables)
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
        self.tables = load_tables(snap_dir / "tables.npz", self.args.algo, self.args.gamma, self.kw)
        truncate_logs(self.out, s["log_bytes"])
        self.state["resumes"].append({"at": utc_now(), "from_step": self.state["step"]})
        print(f"[embed_tabular] RESUME at step {self.state['step']}", flush=True)

    def keys(self, obs) -> list[int]:
        t = time.perf_counter()
        k = self.frontend.keys(obs)
        self.state["frontend_s"] += time.perf_counter() - t
        self.state["frontend_calls"] += 1
        return k

    def solve_and_evaluate(self) -> None:
        a, st, step = self.args, self.state, self.state["step"]
        t = time.perf_counter()
        solved = [tb.before_eval() for tb in self.tables][0]
        solve_s = time.perf_counter() - t
        policy = EmbedPolicy(self.frontend, self.tables)
        res = evaluate(policy, make_env_fn=lambda: make_env(level="1-1", obs_type=obs_type_of(self.frontend)), episodes=a.eval_episodes,
                       seed=a.eval_seed, eps=0.05, random_start_max=30, start_mode="mixed",
                       max_steps_per_episode=2000, on_episode_start=self.frontend.reset)
        agg = res["aggregate"]
        self.logs["eval.csv"].write_many({"train_step": step, **r} for r in res["rows"])
        c = max(policy.calls, 1)
        row = {"train_step": step, "sweeps": solved.get("sweeps"), "delta": solved.get("delta"),
               **self.tables[0].stats(), "ids_medium": self.tables[1].n_cells, "ids_coarse": self.tables[2].n_cells,
               "eval_unseen_id_rate": round(policy.unseen / c, 5), "eval_untried_action_rate": round(policy.untried / c, 5),
               "eval_fallback_rate": round(policy.fallback / c, 5), "eval_max_x_mean": agg["max_x_mean"],
               "solve_s": round(solve_s, 2),
               "frontend_ms": round(1000 * st["frontend_s"] / max(st["frontend_calls"], 1), 3)}
        self.logs["solve.csv"].write(row)
        st["points"].append({"train_step": step, "aggregate": agg, "solve": row, "rows": res["rows"]})
        st["eval_wall_s"] += res["wall_time_s"]
        st["eval_steps"] += res["steps"]
        print(f"eval @ {step:7d} | max_x {agg['max_x_mean']:7.1f} | flags {agg['completion_rate']:.2f} | ids "
              f"{row['cells']} | next {row['next_distinct']} / {row['next_entropy_bits']} bits | unseen "
              f"{row['eval_unseen_id_rate']:.3f} | {row['frontend_ms']} ms/frame | "
              f"{step / (time.perf_counter() - self.t0):.0f} steps/s", flush=True)

    def epsilon(self) -> float:
        a = self.args
        if a.algo == "mbie":
            return 0.0
        if a.algo == "qlearn":
            return a.glie_c / (a.glie_c + self.state["episode"])
        return max(0.05, 1.0 - 0.95 * self.state["step"] / a.eps_steps)

    def episode(self) -> None:
        a, st, env, tables = self.args, self.state, self.env, self.tables
        obs, info = env.reset()
        self.frontend.reset()
        tracker = EpisodeTracker()
        tracker.begin(info)
        ep_return, ep_len, max_x, flag, end = 0.0, 0, int(info["x_pos"]), False, None
        ids = [t.cell(k) for t, k in zip(tables, self.keys(obs))]
        while end is None:
            action = tables[0].explore_action(ids[0], self.epsilon(), self.rng)
            obs, reward, terminated, truncated, info = env.step(action)
            st["step"] += 1
            tracker.step(action, info)
            ep_return += reward
            ep_len += 1
            max_x = max(max_x, int(info["x_pos"]))
            flag = flag or bool(info["flag_get"])
            nxt = [None] * 3 if (terminated or flag) else [t.cell(k) for t, k in zip(tables, self.keys(obs))]
            for t, s, s2 in zip(tables, ids, nxt):
                t.observe(s, action, reward, s2)
                t.tick(st["step"])
            ids = nxt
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
               "max_x": max_x, "flag_get": int(flag), "epsilon": f"{self.epsilon():.6f}", "ids": tables[0].n_cells,
               "wall_time": f"{time.perf_counter() - self.t0:.2f}", "end_reason": end,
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
        st, a = self.state, self.args
        wall = time.perf_counter() - self.t0
        points, last = st["points"], st["points"][-FINAL_EVAL_POINTS:]
        write_summary(self.out, {
            "run_name": Path(self.out).name, "algo": f"B5 {a.algo} on {self.frontend.name}",
            "status": status, "stop_reason": stop_reason, "started_at": st["started_at"], "updated_at": utc_now(),
            "config": {"run": self.config, "config_hash": self.hash, "frontend": self.frontend.name,
                       "fallback": [*LEVELS, "right+A"],
                       "env": {"id": "SuperMarioBros-1-1-v0", "actions": ACTIONS, "skip": 4,
                               "obs": "object map 13x16 x4" if obs_type_of(self.frontend) == "grid" else "grey 84x84 x4",
                               "reward": "gym-super-mario-bros 9.1.0 default"}},
            "git": git_commit(), "versions": versions(), "device": {"type": a.device}, "output_dir": str(self.out),
            "job": {k: os.environ[k] for k in ("MARIO_JOB", "MARIO_RUN_ID") if os.environ.get(k)},
            "totals": {"steps": st["step"], "episodes": st["episode"], **st["totals"], "wall_time_s": round(wall, 2),
                       "steps_per_s": round(st["step"] / max(wall, 1e-9), 1),
                       "eval_wall_time_s": round(st["eval_wall_s"], 2), "eval_steps": st["eval_steps"],
                       "frontend_ms_per_call": round(1000 * st["frontend_s"] / max(st["frontend_calls"], 1), 3)},
            "resumes": st["resumes"],
            "ids": points[-1]["solve"] if points else None,
            "eval": {"protocol": {"seed": a.eval_seed, "eps": 0.05, "random_start_max": 30, "start_mode": "mixed",
                                  "max_steps_per_episode": 2000, "episodes": a.eval_episodes, "level": "1-1",
                                  "note": "selection seed; final scoring once with seed 1000 by the master-table scorer"},
                     "n_points": len(points),
                     "points": [{k: v for k, v in p.items() if k != "rows"} for p in points],
                     "final": {"rule": f"pooled episodes of the last {FINAL_EVAL_POINTS} eval points",
                               "train_steps": [p["train_step"] for p in last],
                               "aggregate": aggregate([r for p in last for r in p["rows"]])}},
            "hacking": flag_run(st["episode_rows"])})

    def close(self) -> None:
        self.env.close()
        for f in self.logs.values():
            f.close()


def main(argv=None) -> int:
    args = parse_args(argv)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    mode, snap_dir = decide_resume(out, args)
    if mode == "finished":
        print(f"[embed_tabular] {out} is already finished; nothing to do", flush=True)
        return 0
    if mode == "fresh":
        clear_stale_logs(out, LOGS)
    if args.fast_cores:
        keep_on_fast_cores()
    set_torch_threads(1)
    trainer = Trainer(args, out, snap_dir)
    try:
        trainer.write("running")
        status = trainer.run()
        if status == "finished":
            save_tables(out / "table_final.npz", trainer.tables)
        trainer.write(status, "total_steps" if status == "finished" else "stop_file")
        if status == "finished":
            remove_snapshots(out)
        print(f"[embed_tabular] {status} at step {trainer.state['step']} -> {out}", flush=True)
    except BaseException as exc:
        trainer.write("failed", f"{type(exc).__name__}: {exc}")
        raise
    finally:
        trainer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
