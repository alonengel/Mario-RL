"""Stage 4: zero-shot evaluation of trained checkpoints on several levels (1-1 -> 1-2).

    python public/project/scripts/eval_generalization.py --out {out} \
        --checkpoint runs/.../ddqn_default_1-1_s0/checkpoint_final.pt \
        --checkpoint runs/.../ppo_default_1-1_s0              (a run folder -> its checkpoint_final.*)
        [--levels 1-1,1-2] [--episodes 10] [--eval-seed 1000] [--eps 0.05] [--start-mode mixed]
        [--ppo-mode deterministic|sampled|both] [--reference random,always_right] [--device auto]

Protocol: exactly the stage-2 evaluator (mario_common.evaluate on baseline_ddqn.env.make_env),
level by level, with the same eval seed for every checkpoint and level, so episode i gets the same
perturbation everywhere (paired). Nothing here trains or adapts: zero-shot, never tune on 1-2.
- DDQN: greedy argmax Q_online. PPO: deterministic and/or seeded sampling (generalization.loaders);
  the stage-2 pilot showed deterministic eval under-rates PPO, "both" reports the two side by side.
- --reference adds non-learning policies (random, always_right, ...) on every level: max_x is in
  level coordinates and 1-2 is a different layout, so a raw gap is only meaningful next to the
  floor on the same level.

Outputs (only under --out / MARIO_OUT; node listener rules):
    eval_levels.csv  one row per episode: label, algo, policy_mode, level, train_step, checkpoint,
                     + mario_common.EVAL_COLUMNS (episode, start_steps, start_redraws, eps_actions,
                     return, length, max_x, flag_get, end_reason, then the stage-3 columns
                     default_return ... hack_flags). Flushed after every evaluation.
    metrics.csv      one row per checkpoint x mode x level (METRICS_COLUMNS): the aggregate plus
                     gap / ratio / above_random vs the base level. The listener rules ask every job
                     for metrics.csv + summary.json. Rewritten (atomically) after every evaluation.
    summary.json    args, protocol, git, versions, device, checkpoints (meta), results (one
                     aggregate per checkpoint x mode x level) and "generalization": per checkpoint x
                     mode x level != base level: gap = max_x_mean(base) - max_x_mean(level), ratio =
                     max_x_mean(level) / max_x_mean(base), completion-rate gap, and the same numbers
                     for the reference policies when they ran. Rewritten after every evaluation.
- a file named STOP in the output folder ends the run cleanly (checked between evaluations and
  every --stop-check-every steps inside one): the unfinished episode is kept in the CSV with
  end_reason "stop_file" and left out of the aggregates; status "stopped", exit 0.
- no network, no subprocesses, no pip.
"""
from __future__ import annotations

import os
import argparse
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

from baseline_ddqn.env import ACTIONS
from mario_common.cpu import keep_on_fast_cores
from mario_common.evaluate import EVAL_COLUMNS, START_MODES, evaluate
from mario_common.run_io import (MetricsWriter, git_commit, resolve_out, should_stop, utc_now, versions,
                                 write_summary)

from .loaders import LoadedPolicy, detect_algo, load_checkpoint, make_reference, resolve_checkpoint

CSV_NAME = "eval_levels.csv"
CSV_COLUMNS = ["label", "algo", "policy_mode", "level", "train_step", "checkpoint", *EVAL_COLUMNS]
PPO_MODES = ("deterministic", "sampled", "both")
METRICS_NAME = "metrics.csv"
METRICS_COLUMNS = ["label", "algo", "policy_mode", "level", "train_step", "n_episodes", "completion_rate",
                   "max_x_mean", "max_x_median", "max_x_std", "return_mean", "default_return_mean",
                   "distinct_episodes", "gap", "ratio", "above_random", "steps", "wall_time_s", "stopped"]


def write_metrics(out: Path, results: list[dict[str, Any]], table: list[dict[str, Any]]) -> Path:
    """metrics.csv: one aggregate row per evaluation (+ its gap vs the base level), atomic rewrite."""
    import csv
    import os

    gaps = {(g["label"], g["policy_mode"], g["level"]): g for g in table}
    path, tmp = out / METRICS_NAME, out / (METRICS_NAME + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=METRICS_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in results:
            agg, g = r["aggregate"], gaps.get((r["label"], r["policy_mode"], r["level"]), {})
            w.writerow({"label": r["label"], "algo": r["algo"], "policy_mode": r["policy_mode"],
                        "level": r["level"], "train_step": r["train_step"],
                        **{k: agg.get(k) for k in ("n_episodes", "completion_rate", "max_x_mean", "max_x_median",
                                                   "max_x_std", "return_mean", "default_return_mean",
                                                   "distinct_episodes")},
                        "gap": g.get("gap"), "ratio": g.get("ratio"), "above_random": g.get("above_random"),
                        "steps": r["steps"], "wall_time_s": r["wall_time_s"], "stopped": int(bool(r["stopped"]))})
    os.replace(tmp, path)
    return path


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", action="append", default=[], metavar="PATH",
                   help="DDQN .pt or PPO .zip, or a run folder (-> checkpoint_final.*); repeatable")
    p.add_argument("--label", action="append", default=[],
                   help="optional label per --checkpoint, same order (default <run folder>/<stem>)")
    p.add_argument("--levels", default="1-1,1-2", help="comma-separated, e.g. 1-1,1-2 (first = base level)")
    p.add_argument("--base-level", default=None, help="level the gap is measured from (default: first of --levels)")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--eval-seed", type=int, default=1000)
    p.add_argument("--eps", type=float, default=0.05)
    p.add_argument("--start-mode", choices=START_MODES, default="mixed")
    p.add_argument("--random-start-max", type=int, default=30)
    p.add_argument("--max-steps-per-episode", type=int, default=2000)
    p.add_argument("--ppo-mode", choices=PPO_MODES, default="both")
    p.add_argument("--sample-seed", type=int, default=0,
                   help="offset added to --eval-seed for PPO sampling (default 0)")
    p.add_argument("--reference", default="",
                   help="comma-separated reference policies on every level: random,always_right,always_right_jump")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--allow-unsafe-load", action="store_true",
                   help="if a checkpoint fails the safe torch.load(weights_only=True), retry with a full pickle "
                        "(can execute code from the file; only for trusted team checkpoints)")
    p.add_argument("--torch-threads", type=int, default=0, help="torch.set_num_threads (0 = leave default)")
    p.add_argument("--resize-backend", choices=["torch", "cv2"], default="torch",
                   help="env resize; use the backend the checkpoints were trained with (cv2 = a separate "
                        "config, slightly different pixels; default torch)")
    p.add_argument("--fast-cores", action="store_true",
                   help="Windows: keep this process off the E-cores (mario_common.cpu; no-op elsewhere)")
    p.add_argument("--stop-check-every", type=int, default=50)
    p.add_argument("--out", default=None, help="output folder (default: env MARIO_OUT)")
    a = p.parse_args(argv)
    a.level_list = [s.strip() for s in a.levels.split(",") if s.strip()]
    a.reference_list = [s.strip() for s in a.reference.split(",") if s.strip()]
    if not a.level_list:
        p.error("--levels is empty")
    a.base_level = a.base_level or a.level_list[0]
    if a.base_level not in a.level_list:
        p.error(f"--base-level {a.base_level} is not in --levels")
    if not a.checkpoint and not a.reference_list:
        p.error("nothing to evaluate: pass --checkpoint and/or --reference")
    if a.label and len(a.label) != len(a.checkpoint):
        p.error("--label must be given once per --checkpoint (or not at all)")
    if a.episodes < 1:
        p.error("--episodes must be >= 1")
    return a


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")
    return torch.device(name)


def validate_levels(levels: list[str]) -> None:
    """Fail fast on a level name gym-super-mario-bros does not register (before any evaluation)."""
    import gymnasium as gym
    import gym_super_mario_bros  # noqa: F401  (registers the envs)

    missing = [lv for lv in levels if f"SuperMarioBros-{lv}-v0" not in gym.registry]
    if missing:
        raise SystemExit(f"unknown level(s) {missing}: expected <world 1-8>-<stage 1-4>, e.g. 1-2")


def generalization_table(results: list[dict[str, Any]], base_level: str) -> list[dict[str, Any]]:
    """Gap and ratio of every (label, mode) between base_level and each other level it ran on."""
    by_key: dict[tuple[str, str], dict[str, dict]] = {}
    for r in results:
        by_key.setdefault((r["label"], r["policy_mode"]), {})[r["level"]] = r
    refs = {(r["policy_mode"], r["level"]): r["aggregate"] for r in results if r["algo"] == "reference"}
    table = []
    for (label, mode), per_level in by_key.items():
        base = per_level.get(base_level)
        if base is None or base["aggregate"].get("n_episodes", 0) == 0:
            continue
        b = base["aggregate"]
        for level, r in per_level.items():
            t = r["aggregate"]
            if level == base_level or t.get("n_episodes", 0) == 0:
                continue
            row = {
                "label": label, "algo": r["algo"], "policy_mode": mode, "train_step": r["train_step"],
                "base_level": base_level, "level": level,
                "max_x_mean_base": b["max_x_mean"], "max_x_mean": t["max_x_mean"],
                "gap": round(b["max_x_mean"] - t["max_x_mean"], 2),
                "ratio": round(t["max_x_mean"] / b["max_x_mean"], 4) if b["max_x_mean"] else None,
                "max_x_median_base": b["max_x_median"], "max_x_median": t["max_x_median"],
                "completion_rate_base": b["completion_rate"], "completion_rate": t["completion_rate"],
                "completion_gap": round(b["completion_rate"] - t["completion_rate"], 4),
                "return_mean_base": b["return_mean"], "return_mean": t["return_mean"],
                "n_episodes": [b["n_episodes"], t["n_episodes"]],
                "distinct_episodes": [b["distinct_episodes"], t["distinct_episodes"]],
            }
            # floor on the same level, if a random reference ran: how far above chance is the agent?
            rnd = refs.get(("random", level))
            if rnd and r["algo"] != "reference":
                row["random_max_x_mean"] = rnd["max_x_mean"]
                row["above_random"] = round(t["max_x_mean"] - rnd["max_x_mean"], 2)
            table.append(row)
    return table


def _jobs(args, device) -> list[tuple[str, dict]]:
    """The (kind, spec) list: checkpoints x PPO modes, then reference policies."""
    jobs = []
    for i, ck in enumerate(args.checkpoint):
        path = resolve_checkpoint(ck)
        algo = detect_algo(path)
        label = args.label[i] if args.label else None
        modes = ["greedy"] if algo == "ddqn" else (
            ["deterministic", "sampled"] if args.ppo_mode == "both" else [args.ppo_mode])
        for m in modes:
            jobs.append(("checkpoint", {"path": path, "label": label, "mode": m}))
    for name in args.reference_list:
        jobs.append(("reference", {"name": name}))
    return jobs


def _load(kind: str, spec: dict, args, device) -> LoadedPolicy:
    if kind == "reference":
        return make_reference(spec["name"])
    mode = "deterministic" if spec["mode"] == "greedy" else spec["mode"]
    return load_checkpoint(spec["path"], device, ppo_mode=mode, sample_seed=args.sample_seed, label=spec["label"],
                           allow_unsafe=args.allow_unsafe_load)


def main(argv=None) -> int:
    args = parse_args(argv)
    out = resolve_out(args)
    t0 = time.perf_counter()
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    if args.fast_cores:
        keep_on_fast_cores()
    device = pick_device(args.device)
    validate_levels(args.level_list)
    jobs = _jobs(args, device)  # resolves every path first: a typo fails before hours of evaluation

    summary: dict[str, Any] = {
        "stage": "stage-4-generalization", "status": "running", "started_at": utc_now(),
        "args": {k: v for k, v in vars(args).items()},
        "protocol": {"evaluator": "mario_common.evaluate", "env": "baseline_ddqn.env.make_env",
                     "resize_backend": args.resize_backend, "levels": args.level_list, "base_level": args.base_level, "episodes": args.episodes,
                     "seed": args.eval_seed, "eps": args.eps, "random_start_max": args.random_start_max,
                     "start_mode": args.start_mode, "max_steps_per_episode": args.max_steps_per_episode,
                     "ppo_mode": args.ppo_mode, "sample_seed": args.sample_seed, "zero_shot": True,
                     "actions": ACTIONS, "action_set": os.environ.get("MARIO_ACTIONS", "right2")},
        "device": {"type": device.type, **({"name": torch.cuda.get_device_name(device)}
                                           if device.type == "cuda" else {})},
        "git": git_commit(), "versions": versions(),
        "checkpoints": [], "results": [], "generalization": [], "steps_total": 0,
    }
    stop_fn = lambda: should_stop(out)  # noqa: E731
    stopped = False
    write_summary(out, summary)
    write_metrics(out, [], [])  # header only, so even a run stopped before its first evaluation has it
    try:
        with MetricsWriter(out / CSV_NAME, CSV_COLUMNS) as csv_out:
            for kind, spec in jobs:
                if stopped or stop_fn():
                    stopped = True
                    break
                pol = _load(kind, spec, args, device)
                summary["checkpoints"].append({"label": pol.label, "path": pol.path, "algo": pol.algo,
                                               "policy_mode": pol.mode, "meta": pol.meta})
                for level in args.level_list:
                    if stop_fn():
                        stopped = True
                        break
                    pol.begin_eval(args.eval_seed)
                    res = evaluate(pol, episodes=args.episodes, seed=args.eval_seed, eps=args.eps,
                                   random_start_max=args.random_start_max, start_mode=args.start_mode,
                                   max_steps_per_episode=args.max_steps_per_episode, level=level,
                                   stop_fn=stop_fn, stop_check_every=args.stop_check_every,
                                   on_episode_start=pol.on_episode_start, resize_backend=args.resize_backend,
                                   obs_type=pol.obs_type)
                    common = {"label": pol.label, "algo": pol.algo, "policy_mode": pol.mode, "level": level,
                              "train_step": pol.train_step, "checkpoint": pol.path or ""}
                    csv_out.write_many({**common, **row} for row in res["rows"])
                    agg = res["aggregate"]
                    summary["results"].append({**common, "aggregate": agg, "steps": res["steps"],
                                               "wall_time_s": res["wall_time_s"], "stopped": res["stopped"]})
                    summary["steps_total"] += res["steps"]
                    summary["generalization"] = generalization_table(summary["results"], args.base_level)
                    summary["wall_time_s"] = round(time.perf_counter() - t0, 2)
                    write_metrics(out, summary["results"], summary["generalization"])
                    write_summary(out, summary)
                    print(f"[{pol.label} | {pol.algo}/{pol.mode} | {level}] n={agg.get('n_episodes', 0)} "
                          f"max_x mean {agg.get('max_x_mean')} median {agg.get('max_x_median')} "
                          f"flag {agg.get('completion_rate')} distinct {agg.get('distinct_episodes')} "
                          f"({res['steps']} steps, {res['wall_time_s']} s)", flush=True)
                    if res["stopped"]:
                        stopped = True
                        break
                del pol
    except Exception:
        summary.update(status="error", error=traceback.format_exc(), finished_at=utc_now(),
                       wall_time_s=round(time.perf_counter() - t0, 2))
        write_summary(out, summary)
        raise
    summary.update(status="stopped" if stopped else "finished", finished_at=utc_now(),
                   wall_time_s=round(time.perf_counter() - t0, 2))
    if stopped:
        summary["stop_reason"] = "stop_file"
    write_summary(out, summary)
    for g in summary["generalization"]:
        print(f"GAP {g['label']} [{g['algo']}/{g['policy_mode']}] {g['base_level']}->{g['level']}: "
              f"{g['max_x_mean_base']} -> {g['max_x_mean']} (gap {g['gap']}, ratio {g['ratio']})", flush=True)
    print(f"{summary['status']}: {len(summary['results'])} evaluations, {summary['steps_total']} steps, "
          f"{summary['wall_time_s']} s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
