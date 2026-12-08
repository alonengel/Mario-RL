"""B0 "looks or layout?": existing networks on 1-1 with recolored frames. Evaluation only, CPU, resumable.

    python -I public/project/scripts/eval_recolor.py

Rerun the same command whenever more networks have arrived: finished jobs (one CSV each in the record's
jobs/) and missing networks are skipped, and the record's analyze.py runs at the end.
  --list      only show which networks are there    --samples   only write the sample-frames picture
Condition "plain" is the unmodified evaluator; "control" (the recolor wrapper, changing nothing) must equal it.
"""
import argparse
import runpy
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import action_set  # noqa: E402

if __name__ == "__main__":   # --actions NAME, before the game is imported (action_set.py)
    action_set.take_flag(sys.argv)

from innovation_eval import EPISODES, NETWORKS, PROTOCOL, TEST_SEED, cpu_only, find_network, run_jobs  # noqa: E402

RECORD = SRC.parents[1] / "experiments/stage-7-innovation/2026-12-07_b0-recolor"
GROUPS = {
    "stage2_ddqn": [f"2026-11-21_stage2-ddqn-1M/stage2_ddqn_s{i}" for i in range(3)],
    "ddqn_nstep3_dueling": [f"2026-11-30_groups-1-3/ddqn_nstep3_dueling_s{i}" for i in range(3)],
    "s6_ppo_nr": [f"2026-11-26_stage6-and-ppo-tuning/s6_ppo_nr_s{i}" for i in range(3)],
    "ppo_g09": [f"2026-11-28_unattended-part4/ppo-g09-lr0.00025-b128_rs15_1-1_s{i}" for i in (10, 11, 12)],
    "ppo_6levels": [f"2026-11-30_follow-ups/g3_ppo_ml6_nr_s{i}" for i in range(3)],
}


def evaluate_job(job: dict) -> list[dict]:
    from generalization.loaders import load_checkpoint, make_reference
    from innovation_eval.recolor import make_recolored_env
    from mario_common.evaluate import evaluate

    if job["path"] is None:
        pol = make_reference("random")
    else:
        pol = load_checkpoint(job["path"], "cpu", ppo_mode="sampled" if job["mode"] == "sampled" else "deterministic")
    pol.begin_eval(TEST_SEED)
    cond = job["condition"]
    kw = {} if cond == "plain" else {"make_env_fn": lambda: make_recolored_env(cond)}
    res = evaluate(pol, episodes=job["episodes"], seed=TEST_SEED, on_episode_start=pol.on_episode_start, **PROTOCOL, **kw)
    common = {k: job[k] for k in ("group", "network", "mode", "condition", "sha256")}
    return [{**common, "train_step": pol.train_step, **r} for r in res["rows"]]


def write_samples(path: Path) -> None:
    """One row per condition (+ the real 1-2): three RGB frames and what the network sees of them."""
    import numpy as np
    from PIL import Image

    from baseline_ddqn.env import LumaGrayscaleObservation, make_env
    from innovation_eval.recolor import CONDITIONS, make_recolored_env

    rows = []
    for cond in (*CONDITIONS, "real 1-2"):
        env = make_env(level="1-2") if cond == "real 1-2" else make_recolored_env(cond)
        tap = env
        while not isinstance(tap, LumaGrayscaleObservation):
            tap = tap.env
        seen = {}
        gray = tap.observation

        def observation(rgb, seen=seen, gray=gray):
            seen["rgb"] = np.array(rgb)
            return gray(rgb)

        tap.observation = observation
        obs, _ = env.reset(seed=0)
        cells = []
        for t in range(1, 23):
            obs, *_ = env.step(int(t % 10 < 6))  # right, jumping most of the time
            if t in (3, 13, 22):
                g = np.repeat(np.repeat(obs[-1], 2, 0), 2, 1)
                pad = np.full((240, 168, 3), 128, np.uint8)
                pad[36:204] = g[..., None]
                cells += [seen["rgb"], pad]
        env.close()
        rows.append(np.concatenate(cells, 1))
    Image.fromarray(np.concatenate(rows, 0)).save(path, optimize=True)
    print("rows top to bottom:", *CONDITIONS, "real 1-2", "->", path)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--networks", type=Path, default=NETWORKS)
    p.add_argument("--out", type=Path, default=RECORD)
    p.add_argument("--episodes", type=int, default=EPISODES, help="only for tests, with another --out")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--list", action="store_true")
    p.add_argument("--samples", action="store_true")
    a = p.parse_args()
    if a.episodes != EPISODES and a.out == RECORD:
        p.error("--episodes other than 30 needs another --out")
    cpu_only()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.samples:
        write_samples(a.out / "sample_frames.png")
        return 0
    from innovation_eval.recolor import CONDITIONS

    jobs, missing = [], []
    nets = [("random", "random", None, "")]
    for group, runs in GROUPS.items():
        for run in runs:
            path, info = find_network(a.networks, run)
            if path is None:
                missing.append(run)
                print(f"MISSING {run}: {info}")
            else:
                nets.append((group, run.split("/")[1], path, info))
    print(f"networks: {len(nets) - 1} ready, {len(missing)} missing", flush=True)
    if a.list:
        return 0
    for group, net, path, sha in nets:
        modes = ["random"] if path is None else ["greedy"] if path.suffix == ".pt" else ["deterministic", "sampled"]
        for mode in modes:
            for cond in ("plain", *CONDITIONS):
                jobs.append({"group": group, "network": net, "mode": mode, "condition": cond, "sha256": sha,
                             "path": path, "episodes": a.episodes,
                             "csv": a.out / "jobs" / f"{cond}__{net}__{mode}.csv"})
    jobs.sort(key=lambda j: (j["mode"] == "sampled", j["network"]))
    failed = run_jobs(evaluate_job, jobs, a.episodes, a.workers)
    if a.out == RECORD:
        runpy.run_path(str(RECORD / "analyze.py"), run_name="__main__")
    print(f"finished: {failed} failed, {len(missing)} networks still missing")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
