"""Summary tables of finished node runs, from their result folders on the `comms` branch. Standard library only.

    python public/project/scripts/collect_node_records.py --comms ../Mario-RL-comms

--comms is a checkout of `comms` (read only). For every record in RECORDS it writes, under public/experiments/:
  runs.csv        one row per training run: score (mean max_x over the last 3 eval points), flags, commit, time
  eval_curve.csv  one row per run and eval point: mean max_x, mean return, flags (the raw eval.csv, averaged)
  config.json     the config all runs of the record share, plus each run's differences
  stage4.csv      one row per eval job, policy mode, level and checkpoint (the job's metrics.csv), if there is one
  videos.csv      one row per video manifest, if there is one
and copies Alon's own summary tables unchanged. Scores are recomputed from eval.csv and must equal the run's
own summary.json and, where there is one, Alon's table; otherwise it stops.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SOURCE = "alon/compute/results/to-baruh"
P1, P2, P3, P4 = ("2026-11-27_unattended-part1", "2026-11-28_unattended-part2",
                  "2026-11-28_unattended-part3", "2026-11-28_unattended-part4")
# record -> (globs of run folders, globs of stage-4 folders, globs of video manifests, files copied unchanged)
RECORDS = {
    "stage-2-dqn-vs-ppo/2026-11-23_node-determinism": (
        ["2026-11-23_deterministic-1M/det1m_ddqn_*", "2026-11-23_miopen-fast-fix/fast1m_ddqn_*",
         "2026-11-23_miopen-fast-fix/fastppo_rs15_*"], [], [],
        ["2026-11-23_deterministic-1M/det1m_compare.txt", "2026-11-23_miopen-fast-fix/fast1m_compare.txt",
         "2026-11-23_miopen-fast-fix/fastppo_compare.txt"]),
    "stage-2-dqn-vs-ppo/2026-11-27_node-5M": ([f"{p}/run-records/long5m_*" for p in (P1, P2)], [], [], []),
    "stage-3-reward-shaping/2026-11-28_node-tuning": (
        [f"{p}/run-records/*-g0*" for p in (P1, P2, P3, P4)], [], [], [f"{P4}/ppo-tuning-grid.csv"]),
    "stage-3-reward-shaping/2026-11-27_node-videos": ([], [], ["2026-11-27_videos/*/*/*_ep*.json"], []),
    "stage-6-novelty/2026-11-30_node-groups-1-3": (
        ["2026-11-30_groups-1-3/run-records/*"], ["2026-11-30_groups-1-3/stage4/*"], [],
        ["2026-11-30_groups-1-3/groups-1-3-runs.csv", "2026-11-30_groups-1-3/groups-1-3-stage4.csv"]),
    "stage-6-novelty/2026-11-30_node-follow-ups": (
        ["2026-11-30_follow-ups/run-records/*"], ["2026-11-30_follow-ups/stage4/*"], [],
        ["2026-11-30_follow-ups/follow-ups-runs.csv", "2026-11-30_follow-ups/follow-ups-stage4.csv",
         "2026-11-30_follow-ups/multi-level-training-by-level.csv"]),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def found(src: Path, patterns: list[str]) -> list[Path]:
    out = []
    for pat in patterns:
        hits = sorted(src.glob(pat))
        if not hits:
            raise SystemExit(f"nothing matches {src / pat}")
        out += hits
    return out


def mean(rows: list[dict], key: str) -> float:
    return sum(float(r[key]) for r in rows) / len(rows)


def flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        out.update(flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {prefix + k: v})
    return out


def collect_run(folder: Path, src: Path) -> tuple[dict, list[dict], dict]:
    s = read_json(folder / "summary.json")
    rows = read_csv(folder / "eval.csv")
    if s["status"] != "finished":
        raise SystemExit(f"{folder}: status {s['status']}")
    steps = sorted({int(r["train_step"]) for r in rows})
    by_step = {t: [r for r in rows if int(r["train_step"]) == t] for t in steps}
    last = [r for t in steps[-3:] for r in by_step[t]]
    score = mean(last, "max_x")
    final = s["final_eval"] if "final_eval" in s else s["eval"]["final"]  # PPO, DDQN
    want = final.get("aggregate", final)["max_x_mean"]
    if abs(score - want) > 0.01:
        raise SystemExit(f"{folder.name}: score {score} != summary.json {want}")
    t = s["totals"]
    cfg = s["config"]["run"]
    run = {"run": folder.name, "algo": s["algo"].split()[0], "seed": cfg["seed"], "commit": s["git"]["commit"],
           "steps": t["steps"], "score": round(score, 1), "final_flags": sum(int(r["flag_get"]) for r in last),
           "final_episodes": len(last), "train_flags": t["flag_gets"], "wall_time_s": t["wall_time_s"],
           "source": folder.relative_to(src).as_posix()}
    curve = [{"run": folder.name, "train_step": k, "episodes": len(v), "max_x_mean": round(mean(v, "max_x"), 1),
              "return_mean": round(mean(v, "default_return"), 1), "flags": sum(int(r["flag_get"]) for r in v)}
             for k, v in by_step.items()]
    return run, curve, flat({**s["config"], "device": s["device"], "versions": s["versions"]})


def check_table(path: Path, runs: list[dict]) -> int:
    """Alon's table against our scores. Returns the number of runs compared."""
    ours = {r["run"]: r for r in runs}
    n = 0
    for row in read_csv(path):
        score = row.get("final_score") or row.get("score_last3_mean_max_x")
        if score is None or row["run"] not in ours:
            continue
        # Both sides are rounded to one digit.
        if abs(float(score) - ours[row["run"]]["score"]) > 0.101:
            raise SystemExit(f"{path.name}: {row['run']} {score} != {ours[row['run']]['score']}")
        n += 1
    return n


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--comms", type=Path, required=True, help="checkout of the comms branch (read only)")
    p.add_argument("--out", type=Path, default=REPO / "public" / "experiments")
    a = p.parse_args(argv)
    src = a.comms / SOURCE
    for record, (run_globs, eval_globs, video_globs, copies) in RECORDS.items():
        out = a.out / record
        out.mkdir(parents=True, exist_ok=True)
        runs, curves, configs = [], [], {}
        for folder in found(src, run_globs):
            run, curve, cfg = collect_run(folder, src)
            runs.append(run)
            curves += curve
            cfg = {k: v for k, v in cfg.items() if not k.endswith("run_name")}
            configs[run["run"]] = json.loads(json.dumps(cfg))
        if len(configs) != len(runs):
            raise SystemExit(f"{record}: duplicate run names")
        if runs:
            write_csv(out / "runs.csv", runs)
            write_csv(out / "eval_curve.csv", curves)
            first = next(iter(configs.values()))
            shared = {k: v for k, v in first.items() if all(k in c and c[k] == v for c in configs.values())}
            doc = {"shared": shared,
                   "runs": {n: {k: v for k, v in c.items() if k not in shared} for n, c in configs.items()}}
            (out / "config.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
        evals = []
        for folder in found(src, eval_globs):
            if read_json(folder / "summary.json")["status"] != "finished":
                raise SystemExit(f"{folder}: not finished")
            evals += [{"eval_job": folder.name, **r} for r in read_csv(folder / "metrics.csv")]
        if evals:
            write_csv(out / "stage4.csv", evals)
        videos = []
        keys = ("stage", "run", "policy_mode", "level", "episode", "max_x", "length", "flag_get", "matches_eval",
                "train_step", "sha256")
        for path in found(src, video_globs):
            m = read_json(path)
            videos.append({**{k: m[k] for k in keys}, "select": " ".join(m["select"]),
                           "source": path.relative_to(src).as_posix()})
        if videos:
            write_csv(out / "videos.csv", videos)
        checked = 0
        for path in found(src, copies):
            shutil.copyfile(path, out / path.name)
            if path.suffix == ".csv":
                checked += check_table(path, runs)
        print(f"{record}: {len(runs)} runs ({checked} scores equal Alon's table), {len(evals)} stage-4 rows, "
              f"{len(videos)} videos")


if __name__ == "__main__":
    main()
