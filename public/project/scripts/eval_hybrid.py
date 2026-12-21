"""B3: PPO + DDQN hybrid (innovation_eval.hybrid). Evaluation only, CPU, resumable.

    python -I public/project/scripts/eval_hybrid.py

Rerun the same command when more networks have arrived: finished jobs and missing pairs are skipped.
1. scale: the DDQN parent's mean |Q gap| in its own seed-2000 evaluation on 1-1 (from the pure-DDQN job).
2. tune: seed 2000, 1-1, beta 0 / 0.5 / 1 / 2 + pure DDQN + both parents through the unmodified loader.
3. choose ONE beta for all pairs (highest mean score over pairs; tie -> the smaller), only when ALL pairs
   are tuned. Written once to chosen_beta.json and never re-chosen.
4. test: seed 1000 on 1-1, 1-2, 1-3: the chosen beta, beta 0, pure DDQN, both parents.
"""
import argparse
import json
import math
import runpy
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import action_set  # noqa: E402

if __name__ == "__main__":   # --actions NAME, before the game is imported (action_set.py)
    action_set.take_flag(sys.argv)

from innovation_eval import (EPISODES, NETWORKS, PROTOCOL, TEST_SEED, TUNE_SEED, check_level, cpu_only,  # noqa: E402
                             find_network, is_done, read_csv, run_jobs)

RECORD = SRC.parents[1] / "experiments/stage-7-innovation/2026-12-07_b3-hybrid"
PAIRS = {f"s{i}": (f"2026-11-26_stage6-and-ppo-tuning/s6_ppo_nr_s{i}",
                   f"2026-11-30_groups-1-3/ddqn_nstep3_dueling_s{i}") for i in range(3)}
BETAS = (0.0, 0.5, 1.0, 2.0)
TEST_LEVELS = ("1-1", "1-2", "1-3")


def evaluate_job(job: dict) -> list[dict]:
    from generalization.loaders import load_checkpoint
    from innovation_eval.hybrid import HybridPolicy
    from mario_common.evaluate import evaluate

    check_level(job["level"])
    v = job["variant"]
    if v in ("parent_ppo", "parent_ddqn"):
        pol, extra = load_checkpoint(job["ppo"] if v == "parent_ppo" else job["ddqn"], "cpu"), None
        pol.begin_eval(job["seed"])
    else:
        beta = math.inf if v == "pure_ddqn" else float(v.removeprefix("beta"))
        pol = HybridPolicy(job["ppo"], job["ddqn"], beta, job["scale"])
        extra = pol.stats
    res = evaluate(pol, episodes=job["episodes"], seed=job["seed"], level=job["level"],
                   on_episode_start=pol.on_episode_start,
                   **({} if pol.obs_type == "pixels" else {"obs_type": pol.obs_type}), **PROTOCOL)
    common = {k: job[k] for k in ("pair", "variant", "level", "seed", "scale")}
    return [{**common, **r, **(extra[i] if extra else {})} for i, r in enumerate(res["rows"])]


def score(path: Path) -> float:
    rows = read_csv(path)
    return sum(float(r["max_x"]) for r in rows) / len(rows)


def scale_of(path: Path) -> float:
    rows = read_csv(path)
    return sum(float(r["abs_gap_sum"]) for r in rows) / sum(int(r["decisions"]) for r in rows)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--networks", type=Path, default=NETWORKS)
    p.add_argument("--out", type=Path, default=RECORD)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--episodes", type=int, default=EPISODES, help="only for tests, with another --out")
    p.add_argument("--pair", action="append", default=[], metavar="NAME,PPO_RUN,DDQN_RUN",
                   help="replace the planned pairs (only for tests, with another --out)")
    p.add_argument("--list", action="store_true", help="only show which networks are there")
    a = p.parse_args()
    pairs = {n: (x, y) for n, x, y in (s.split(",") for s in a.pair)} or PAIRS
    if (a.pair or a.episodes != EPISODES) and a.out == RECORD:
        p.error("--pair / --episodes need another --out")
    cpu_only()
    ready = {}
    for name, runs in pairs.items():
        found = [find_network(a.networks, r) for r in runs]
        for run, (path, info) in zip(runs, found):
            print(f"{name} {'ready  ' if path else 'MISSING'} {run} {'' if path else info}")
        if all(path for path, _ in found):
            ready[name] = {"ppo": found[0][0], "ddqn": found[1][0]}
    if a.list:
        return 0
    if not ready:
        print("no complete pair yet: nothing to run")
        return 0

    def job(pair, variant, level, seed, scale):
        return {"pair": pair, "variant": variant, "level": level, "seed": seed, "scale": scale, **ready[pair],
                "episodes": a.episodes, "csv": a.out / "jobs" / f"seed{seed}__{level}__{pair}__{variant}.csv"}

    failed = run_jobs(evaluate_job, [job(n, v, "1-1", TUNE_SEED, 1.0) for n in ready
                                     for v in ("pure_ddqn", "parent_ppo", "parent_ddqn")], a.episodes, a.workers)
    if failed:
        return 1
    scales = {n: scale_of(job(n, "pure_ddqn", "1-1", TUNE_SEED, 1.0)["csv"]) for n in ready}
    print("scales", scales)
    tune = {(n, b): job(n, f"beta{b:g}", "1-1", TUNE_SEED, scales[n]) for n in ready for b in BETAS}
    if run_jobs(evaluate_job, tune.values(), a.episodes, a.workers):
        return 1
    chosen = a.out / "chosen_beta.json"
    if len(ready) < len(pairs):
        print(f"{len(ready)} of {len(pairs)} pairs tuned: beta is chosen when all are, no test yet")
    else:
        if not chosen.exists():
            assert all(is_done(Path(j["csv"]), a.episodes) for j in tune.values())
            means = {b: sum(score(tune[n, b]["csv"]) for n in ready) / len(ready) for b in BETAS}
            best = max(BETAS, key=lambda b: (means[b], -b))
            chosen.write_text(json.dumps({"beta": best, "seed": TUNE_SEED, "level": "1-1", "scales": scales,
                                          "mean_score_by_beta": {f"{b:g}": round(m, 2) for b, m in means.items()}},
                                         indent=2) + "\n", encoding="utf-8")
        beta = json.loads(chosen.read_text(encoding="utf-8"))["beta"]
        print("chosen beta", beta)
        variants = ["parent_ppo", "parent_ddqn", "pure_ddqn", "beta0"] + ([f"beta{beta:g}"] if beta else [])
        failed = run_jobs(evaluate_job, [job(n, v, lv, TEST_SEED, scales[n]) for lv in TEST_LEVELS for n in ready
                                         for v in variants], a.episodes, a.workers)
    runpy.run_path(str(RECORD / "analyze.py"), init_globals={"OUT": a.out.resolve()}, run_name="__main__")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
