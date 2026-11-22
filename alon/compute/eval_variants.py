"""Re-evaluate saved stage-2 checkpoints under alternative evaluation rules (Baruh's decisions 5 and 8).

Uses PR #4's own code (generalization.loaders + mario_common.evaluate) from --src; nothing is trained.
Variants, each one change against the proposal protocol (eps 0.05, mixed random starts 0-30,
10 episodes, eval seed 1000, 2,000-step cap):
  proposal        the proposal itself: greedy DDQN / deterministic PPO. Must reproduce the run's eval.csv
                  episode for episode; this checks the harness (the "match" column in the summary).
  sampled         PPO only (decision 8): actions drawn from the policy (loaders' seeded sampling,
                  sample_seed 0 as in generalization.evaluate_levels); eps 0.05 and starts unchanged.
  starts_actions  decision 5 alternative: random-start prefix from the 2-action set only.
  sticky          decision 5 alternative: sticky actions (Machado et al. 2018) with p = 0.25 on top of
                  the proposal; applied per AGENT step (4 frames), not per frame. Seeded from each
                  episode's reset seed, so episodes stay paired across checkpoints.
Score per variant = pooled mean max_x over the last 3 eval points (30 episodes), as in the proposal.

usage: python -u eval_variants.py --out {out} --src <code>/public/project/src --runs-dir <dir>
       --runs r1,r2 --variants proposal,sampled [--points all|last3] [--device cuda]
"""
import argparse
import csv
import json
import os
import re
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--src", required=True)
p.add_argument("--runs-dir", required=True)
p.add_argument("--runs", required=True)
p.add_argument("--variants", required=True)
p.add_argument("--points", choices=["all", "last3"], default="all")
p.add_argument("--device", default="cuda")
p.add_argument("--sticky-p", type=float, default=0.25)
args = p.parse_args()
sys.path.insert(0, args.src)

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from baseline_ddqn.env import make_env  # noqa: E402
from generalization.loaders import load_ddqn, load_ppo  # noqa: E402
from mario_common.evaluate import EVAL_COLUMNS, aggregate, evaluate  # noqa: E402
from mario_common.run_io import should_stop  # noqa: E402

SEED, EPISODES, EPS, START_MAX, MAX_STEPS = 1000, 10, 0.05, 30, 2000
VARIANTS = ("proposal", "sampled", "starts_actions", "sticky")


class StickyActions(gym.Wrapper):
    """With probability p the env repeats the previously executed action instead of the chosen one."""

    def __init__(self, env, prob):
        super().__init__(env)
        self.prob, self.prev, self.rng = prob, None, np.random.default_rng(0)

    def reset(self, *, seed=None, options=None):
        self.rng = np.random.default_rng([0 if seed is None else int(seed), 2_025])
        self.prev = None
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        if self.prev is not None and self.rng.random() < self.prob:
            action = self.prev
        self.prev = action
        return self.env.step(action)


def checkpoints(run_out):
    """[(train_step, path)] sorted; the final checkpoint only if no step file has its train step."""
    found = []
    for name in os.listdir(run_out):
        m = re.fullmatch(r"checkpoint_step(\d+)\.(pt|zip)", name)
        if m:
            found.append((int(m.group(1)), os.path.join(run_out, name)))
    finals = [os.path.join(run_out, n) for n in ("checkpoint_final.pt", "checkpoint_final.zip")
              if os.path.exists(os.path.join(run_out, n))]
    return sorted(found), finals[0] if finals else None


def load(path, mode):
    if path.endswith(".pt"):
        return load_ddqn(path, args.device)
    return load_ppo(path, args.device, deterministic=(mode != "sampled"), sample_seed=0)


def read_eval_csv(run_out):
    rows = {}
    with open(os.path.join(run_out, "eval.csv"), newline="") as f:
        for r in csv.DictReader(f):
            rows[(int(r["train_step"]), int(r["episode"]))] = r
    return rows


os.makedirs(args.out, exist_ok=True)
runs = args.runs.split(",")
variants = args.variants.split(",")
bad = [v for v in variants if v not in VARIANTS]
if bad:
    sys.exit(f"unknown variants {bad}; choose from {VARIANTS}")
csv_path = os.path.join(args.out, "eval_variants.csv")
new_file = not os.path.exists(csv_path)
fcsv = open(csv_path, "a", newline="", encoding="utf-8")
writer = csv.DictWriter(fcsv, fieldnames=["run", "variant", "checkpoint", "train_step", *EVAL_COLUMNS],
                        extrasaction="ignore")
if new_file:
    writer.writeheader()
summary = {"settings": {**vars(args), "seed": SEED, "episodes": EPISODES, "eps": EPS,
                        "random_start_max": START_MAX, "max_steps": MAX_STEPS}, "results": [], "finals": []}
t_all = time.perf_counter()
stopped = False
for run in runs:
    run_out = os.path.join(args.runs_dir, run, "out")
    steps, final = checkpoints(run_out)
    is_ppo = (final or steps[0][1]).endswith(".zip")
    reference = read_eval_csv(run_out)
    for variant in variants:
        if variant == "sampled" and not is_ppo:
            continue
        points = list(steps)
        if final:
            pol_final = load(final, "deterministic")
            fs = int(pol_final.train_step)
            if fs not in {s for s, _ in points}:
                points.append((fs, final))
            points.sort()
        if args.points == "last3":
            points = points[-3:]
        pooled = []
        for step, path in points:
            if should_stop(args.out):
                stopped = True
                break
            pol = load(path, variant)
            env_fn = (lambda: StickyActions(make_env(level="1-1"), args.sticky_p)) if variant == "sticky" else None
            pol.begin_eval(SEED)
            res = evaluate(pol, make_env_fn=env_fn, episodes=EPISODES, seed=SEED, eps=EPS,
                           random_start_max=START_MAX,
                           start_mode="actions" if variant == "starts_actions" else "mixed",
                           max_steps_per_episode=MAX_STEPS, stop_fn=lambda: should_stop(args.out),
                           on_episode_start=pol.on_episode_start)
            rows = res["rows"]
            for r in rows:
                writer.writerow({"run": run, "variant": variant, "checkpoint": os.path.basename(path),
                                 "train_step": step, **r})
            fcsv.flush()
            match = None
            if variant == "proposal":
                same = 0
                for r in rows:
                    ref = reference.get((step, r["episode"]))
                    if ref and all(str(r[k]) == ref[k] for k in ("length", "max_x", "flag_get", "end_reason")) \
                            and abs(float(ref["return"]) - float(r["return"])) < 1e-6:
                        same += 1
                match = f"{same}/{len(rows)}"
            agg = res["aggregate"]
            summary["results"].append({"run": run, "variant": variant, "train_step": step,
                                       "checkpoint": os.path.basename(path), "aggregate": agg,
                                       "match_eval_csv": match, "wall_time_s": res["wall_time_s"]})
            pooled.append(rows)
            print(f"{run} {variant} step {step}: mean max_x {agg.get('max_x_mean')} "
                  f"distinct {agg.get('distinct_episodes')} completion {agg.get('completion_rate')}"
                  f"{' match ' + match if match else ''} ({res['wall_time_s']} s)", flush=True)
            if res["stopped"]:
                stopped = True
                break
        if stopped:
            break
        last3 = [r for rows in pooled[-3:] for r in rows if r["end_reason"] != "stop_file"]
        if last3:
            final_score = {"run": run, "variant": variant, "points": [s for s, _ in points[-3:]],
                           "episodes": len(last3),
                           "max_x_mean": round(float(np.mean([r["max_x"] for r in last3])), 1),
                           "completion_rate": round(float(np.mean([r["flag_get"] for r in last3])), 4)}
            summary["finals"].append(final_score)
            print(f"FINAL {run} {variant}: {final_score}", flush=True)
        tmp = os.path.join(args.out, "summary_variants.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1)
        os.replace(tmp, os.path.join(args.out, "summary_variants.json"))
    if stopped:
        break
fcsv.close()
summary["status"] = "stopped" if stopped else "finished"
summary["wall_time_s"] = round(time.perf_counter() - t_all, 1)
tmp = os.path.join(args.out, "summary_variants.json.tmp")
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=1)
os.replace(tmp, os.path.join(args.out, "summary_variants.json"))
print(f"{summary['status']} in {summary['wall_time_s']} s", flush=True)
