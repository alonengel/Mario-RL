"""Final evaluation of the saved cell tables (stage-4 protocol, level 1-1).

    python public/experiments/stage-7-innovation/2026-12-08_b4-exact-solver/evaluate.py --runs <runs folder> [--workers 5]

Writes episodes.csv (30 episodes per run). Also checks that the first 10 repeat the run's own last evaluation.
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "project" / "src"))


def one(job):
    import torch

    from cell_solver.cells import FALLBACK
    from cell_solver.train import EVAL_PROTOCOL, CellPolicy, load_tables
    from mario_common import evaluate

    torch.set_num_threads(1)
    run, size = job
    tables = load_tables(run / "table_final.npz", FALLBACK[size])
    policy = CellPolicy(FALLBACK[size], tables)
    rows = evaluate(policy, episodes=30, make_env_fn=policy.make_eval_env, **EVAL_PROTOCOL)["rows"]
    own = [r for r in csv.DictReader(open(run / "eval.csv", encoding="utf-8")) if r["train_step"] == "1000000"]
    same = [int(r["max_x"]) for r in rows[:10]] == [int(float(r["max_x"])) for r in own]
    return [{"run": run.name, "cells": size, "seed": run.name[-1], "repeats_last_eval": same, **r} for r in rows]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True, type=Path)
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    jobs = [(a.runs / f"b4_{c}_s{s}", c) for c in ("coarse", "medium", "fine") for s in range(3)]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for rs in ex.map(one, jobs) for r in rs]
    with open(HERE / "episodes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for run, _ in jobs:
        mine = [r for r in rows if r["run"] == run.name]
        print(run.name, round(sum(r["max_x"] for r in mine) / 30, 1), "flags", sum(r["flag_get"] for r in mine),
              "repeats the last evaluation:", mine[0]["repeats_last_eval"])


if __name__ == "__main__":
    main()
