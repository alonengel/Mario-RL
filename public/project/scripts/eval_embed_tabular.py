"""B5 final scoring: every seed's final table, once (30 episodes, seed 1000). Resumable, one CSV per job.

    python -I public/project/scripts/eval_embed_tabular.py --runs <b5 runs dir> --out <dir> [--only p2A_down16] [--workers 4]
    python -I public/project/scripts/eval_embed_tabular.py --runs <dir> --out <dir> --check      # loader check
    python -I public/project/scripts/eval_embed_tabular.py --runs <dir> --out <dir> --report

Same protocol as the master table. --check replays each run's last training evaluation (seed 2000, 10 episodes)
from its saved table; it must match eval.csv episode by episode before any score counts.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import action_set  # noqa: E402

if __name__ == "__main__":   # --actions NAME, before the game is imported; worker processes inherit it
    action_set.take_flag(sys.argv)
TEST7 = ("2-1", "3-3", "4-2", "5-1", "6-2", "6-4", "7-1")
CELLS = [("plain", "1-1"), ("dark_sky", "1-1"), ("plain", "1-2"), ("plain", "1-3")] + [("plain", lv) for lv in TEST7]
RANDOM_REF = Path(r"A:\courses\reinforcement learning\project\runs\stage-8-levels\random-ref") / os.environ.get("MARIO_ACTIONS", "right2") / "metrics.csv"
_cache: dict = {}


def load(run: Path):
    if run not in _cache:
        from embed_tabular.frontends import make_frontend
        from embed_tabular.train import algo_kw, load_tables
        from mario_common.cpu import set_torch_threads

        set_torch_threads(1)
        c = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        if c["status"] != "finished":
            raise RuntimeError(f"{run.name}: status {c['status']}")
        c = c["config"]["run"]
        have = os.environ.get("MARIO_ACTIONS", "right2")
        if c.get("action_set", "right2") != have:
            raise RuntimeError(f"{run.name}: trained with {c.get('action_set', 'right2')}, this process has {have} (--actions)")
        a = argparse.Namespace(**c)
        fe = make_frontend(a.frontend, "cuda" if a.frontend.startswith("dino") else "cpu")
        _cache.clear()
        _cache[run] = (fe, load_tables(run / "table_final.npz", a.algo, a.gamma, algo_kw(a)))
    return _cache[run]


def play(run: Path, cond: str, level: str, seed: int, episodes: int):
    from embed_tabular.frontends import obs_type_of
    from embed_tabular.train import EmbedPolicy
    from innovation_eval.master_table import recolored_env
    from mario_common import evaluate

    fe, tables = load(run)
    pol = EmbedPolicy(fe, tables)
    res = evaluate(pol, make_env_fn=lambda: recolored_env(cond, level, obs_type_of(fe)), episodes=episodes, seed=seed,
                   eps=0.05, random_start_max=30, start_mode="mixed", max_steps_per_episode=2000,
                   on_episode_start=fe.reset)
    c = max(pol.calls, 1)
    rates = {"unseen_rate": round(pol.unseen / c, 5), "fallback_rate": round(pol.fallback / c, 5)}
    return [{"network": run.name, "condition": cond, "level": level, **r, **rates} for r in res["rows"]]


def job(run: Path, cond: str, level: str, path: Path, seed: int, episodes: int) -> str:
    rows = play(run, cond, level, seed, episodes)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)
    return f"{path.stem}: {statistics.mean(int(r['max_x']) for r in rows):.1f}"


def read(path: Path):
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def check(runs, out: Path) -> bool:
    ok = True
    for run in runs:
        f = out / "check" / f"{run.name}.csv"
        if not f.is_file():
            continue
        last = [r for r in read(run / "eval.csv")]
        last = [r for r in last if r["train_step"] == last[-1]["train_step"]]
        same = [(r["max_x"], r["length"]) for r in read(f)] == [(r["max_x"], r["length"]) for r in last]
        ok &= same
        print(f"CHECK {'OK  ' if same else 'FAIL'} {run.name}")
    return ok


def report(runs, out: Path) -> None:
    ref = {r["level"]: float(r["max_x_mean"]) for r in read(RANDOM_REF) if r["policy_mode"] == "random"}
    rows = []
    for run in runs:
        m, row = {}, {"network": run.name}
        for cond, lv in CELLS:
            f = out / "jobs" / f"{cond}__{lv}__{run.name}.csv"
            if f.is_file():
                d = read(f)
                m[cond, lv] = statistics.mean(int(x["max_x"]) for x in d)
                row[f"{cond}_{lv}"] = round(m[cond, lv], 1)
                if (cond, lv) == ("plain", "1-1"):
                    row |= {"flags_1-1": sum(int(x["flag_get"]) for x in d), "unseen_1-1": d[0]["unseen_rate"]}
        if all(("plain", lv) in m for lv in TEST7):
            row["test7"] = round(statistics.mean(m["plain", lv] / ref[lv] for lv in TEST7), 3)
        rows.append(row)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", default="", help="comma list of run-name prefixes")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--check", action="store_true")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    pre = tuple(x for x in a.only.split(",") if x) or ("p2",)
    runs = [r for r in sorted(a.runs.iterdir()) if r.name.startswith(pre) and (r / "table_final.npz").is_file()
            and json.loads((r / "summary.json").read_text(encoding="utf-8"))["status"] == "finished"]
    if a.report:
        report(runs, a.out)
        return 0
    if a.check:
        todo = [(r, "plain", "1-1", a.out / "check" / f"{r.name}.csv", 2000, 10) for r in runs]
    else:
        todo = [(r, c, lv, a.out / "jobs" / f"{c}__{lv}__{r.name}.csv", 1000, 30) for r in runs for c, lv in CELLS]
    todo = [t for t in todo if not t[3].is_file()]
    print(f"{len(runs)} runs, {len(todo)} jobs to run", flush=True)
    failed = 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(job, *t): t for t in todo}
        for f in as_completed(futs):
            try:
                print(f.result(), flush=True)
            except Exception as exc:
                failed += 1
                print(f"FAILED {futs[f][3].stem}: {type(exc).__name__}: {exc}", flush=True)
    if a.check:
        return 0 if check(runs, a.out) and not failed else 1
    report(runs, a.out)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
