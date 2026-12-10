"""Stage 9: a decision model plays Mario, scored with the stage-8 protocol. No training.

    python public/project/scripts/eval_decision_model.py --actions simple7 --decider laya \
        --levels 1-1,2-1,3-3,4-2,5-1,6-2,6-4,7-1 --episodes 30 --out <dir>

Every decision (every 4 frames, as for the agents) the decider reads state_text.describe(obs) of the
object grid and picks one button option. evaluate() adds the same perturbations as for every agent
(random start 0-30, a random press with probability eps, 2,000-step cap, seed 1000).

Writes episodes.csv (label, level + EVAL_COLUMNS, one row per episode, appended after each level) and
summary.json (args, protocol, per-level mean max x, decision latency).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from action_set import current as current_actions
from mario_common.evaluate import EVAL_COLUMNS, evaluate
from mario_common.run_io import git_commit

from .deciders import make
from .state_text import describe


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--decider", default="right", help="right | laya")
    ap.add_argument("--levels", default="1-1")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--eval-seed", type=int, default=1000)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--random-start-max", type=int, default=30)
    ap.add_argument("--max-steps-per-episode", type=int, default=2000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    actions = current_actions()
    decider = make(args.decider, actions)
    policy = lambda obs: decider.decide(describe(obs))  # noqa: E731

    episodes_csv = out / "episodes.csv"
    with open(episodes_csv, "w", newline="", encoding="utf-8") as fh:
        csv.DictWriter(fh, fieldnames=["label", "level", *EVAL_COLUMNS]).writeheader()
    per_level, protocol, t0 = {}, None, time.perf_counter()
    for level in args.levels.split(","):
        res = evaluate(policy, episodes=args.episodes, seed=args.eval_seed, eps=args.eps,
                       random_start_max=args.random_start_max, max_steps_per_episode=args.max_steps_per_episode,
                       level=level, obs_type="grid")
        protocol = res["protocol"]
        with open(episodes_csv, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["label", "level", *EVAL_COLUMNS], extrasaction="ignore")
            for row in res["rows"]:
                w.writerow({"label": decider.name, "level": level, **row})
        xs = [r["max_x"] for r in res["rows"]]
        per_level[level] = {"max_x_mean": round(statistics.mean(xs), 2), "flags": sum(r["flag_get"] for r in res["rows"]),
                            "steps": res["steps"], "wall_time_s": res["wall_time_s"]}
        print(f"[{decider.name} | {level}] n={len(xs)} max_x mean {per_level[level]['max_x_mean']} "
              f"flags {per_level[level]['flags']} ({res['steps']} steps, {res['wall_time_s']} s)", flush=True)

    lat = getattr(decider, "latency_s", [])
    summary = {"stage": "stage-9-decision-models", "decider": decider.name, "args": vars(args),
               "actions": ["+".join(a) for a in actions], "protocol": protocol, "git": git_commit(),
               "levels": per_level, "wall_time_s": round(time.perf_counter() - t0, 1),
               "decision_latency_ms": ({"median": round(1000 * statistics.median(lat), 2),
                                        "p90": round(1000 * sorted(lat)[int(0.9 * (len(lat) - 1))], 2), "n": len(lat)}
                                       if lat else None)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    return 0
