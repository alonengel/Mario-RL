"""Quick checks for mario_common (seconds, no training, no GPU needed).

    python -m mario_common.selfcheck [--out DIR]          (from public/project/src)
    python public/project/src/mario_common/selfcheck.py   (as a file, e.g. a listener job: no -m there)

1. evaluate(): a random policy for 2 short episodes with the default protocol (eps 0.05 + random
   starts); every row has the EVAL_COLUMNS keys and the aggregate has the protocol metrics.
2. reproducibility: the same seed gives exactly the same rows.
3. why diversity is needed: a deterministic policy (always "right") with eps 0 and no random start
   plays the same episode twice (1 distinct episode). Prints how many distinct episodes each
   random-start mode alone gives, and the default protocol (must be > 1).
4. run_io: MetricsWriter (header once, append, header mismatch refused), write_summary (atomic,
   readable JSON), should_stop, resolve_out, git_commit, versions.
5. hacking (stage 3): synthetic episode rows trip exactly the intended heuristic flags (stall,
   death after a stall, clock out, jump spam, score farming, unexplained shaped reward) and a clean
   row trips none; a run whose return rises while max_x stays flat gets "return_up_x_flat".
Writes only under --out (default MARIO_OUT; else a temporary folder that is removed at the end).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):  # run as a file: put public/project/src on the import path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from mario_common.evaluate import EVAL_COLUMNS, START_MODES, evaluate
from mario_common.run_io import (
    MetricsWriter, git_commit, resolve_out, set_seeds, should_stop, versions, write_summary,
)

SHORT = 60  # agent steps per episode: enough to reach (or die at) the first Goomba


def check_evaluate_random() -> dict:
    rng = np.random.default_rng(123)
    res = evaluate(lambda obs: int(rng.integers(2)), episodes=2, seed=0, max_steps_per_episode=SHORT)
    rows, agg = res["rows"], res["aggregate"]
    assert len(rows) == 2 and all(set(EVAL_COLUMNS) <= set(r) for r in rows), rows
    for key in ("completion_rate", "max_x_mean", "max_x_median", "max_x_max", "return_mean", "length_mean"):
        assert key in agg, key
    assert all(0 < r["length"] <= SHORT for r in rows), rows
    print(f"random policy, 2 episodes: {[(r['start_steps'], r['length'], r['max_x'], r['end_reason']) for r in rows]}"
          f"  (start_steps, length, max_x, end)")
    print(f"  aggregate: completion {agg['completion_rate']}, max_x mean {agg['max_x_mean']} / median "
          f"{agg['max_x_median']} / max {agg['max_x_max']}, return mean {agg['return_mean']}, "
          f"length mean {agg['length_mean']}  ({res['steps']} steps, {res['wall_time_s']} s)")
    return res


def check_reproducible() -> None:
    def run():
        return evaluate(lambda obs: 0, episodes=2, seed=7, max_steps_per_episode=SHORT)["rows"]

    a, b = run(), run()
    assert a == b, f"same seed, different rows:\n{a}\n{b}"
    print("reproducible: same seed -> identical rows")


def check_diversity(n: int = 6) -> None:
    right = lambda obs: 0  # noqa: E731  deterministic policy: always action 0 = "right"
    plain = evaluate(right, episodes=2, seed=0, eps=0.0, random_start_max=0, max_steps_per_episode=SHORT)
    n_plain = plain["aggregate"]["distinct_episodes"]
    assert n_plain == 1, "emulator no longer deterministic? (expected one identical episode)"
    counts = {}
    for mode in START_MODES:  # random start only (eps 0): how much does each prefix mode diversify?
        r = evaluate(right, episodes=n, seed=0, eps=0.0, start_mode=mode, max_steps_per_episode=SHORT)
        counts[f"start {mode}"] = r["aggregate"]["distinct_episodes"]
    counts["default (eps 0.05 + mixed)"] = evaluate(
        right, episodes=n, seed=0, max_steps_per_episode=SHORT)["aggregate"]["distinct_episodes"]
    print(f"deterministic policy (always right): eps 0 + no random start -> {n_plain} distinct of 2")
    print("  distinct of " + str(n) + ": " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    assert counts["default (eps 0.05 + mixed)"] > 1, "the default protocol did not diversify the episodes"


def check_run_io(out: Path) -> None:
    cols = ["episode", "max_x"]
    path = out / "selfcheck_metrics.csv"
    path.unlink(missing_ok=True)
    with MetricsWriter(path, cols) as w:
        w.write({"episode": 0, "max_x": 296})
    with MetricsWriter(path, cols) as w:  # reopen: appends, no second header
        w.write({"episode": 1})  # missing key -> empty cell
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines == ["episode,max_x", "0,296", "1,"], lines
    try:
        MetricsWriter(path, ["other"])
        raise AssertionError("header mismatch was not refused")
    except ValueError:
        pass
    target = write_summary(out, {"status": "selfcheck", "x": np.int64(3), "git": git_commit(),
                                 "versions": versions()}, name="selfcheck_summary.json")
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["x"] == 3 and not (out / ".selfcheck_summary.json.tmp").exists()
    assert not should_stop(out)
    (out / "STOP").write_text("", encoding="utf-8")
    assert should_stop(out)
    (out / "STOP").unlink()
    assert resolve_out(str(out), create=False) == out.resolve()
    assert resolve_out(argparse.Namespace(out=str(out)), create=False) == out.resolve()
    g, v = data["git"], data["versions"]
    print(f"run_io ok: metrics csv, atomic summary, STOP, resolve_out | git {g['commit']} ({g['source']}) "
          f"| torch {v.get('torch')}, gymnasium {v.get('gymnasium')}, sb3 {v.get('stable-baselines3')}")


def check_hacking() -> None:
    from mario_common.hacking import flag_episode, flag_run
    from shaping.rewards import ShapingConfig

    base = dict(length=300, max_x=1200, flag_get=0, end_reason="terminated", stall_frac=0.1, stall_tail=3,
                jump_frac=0.5, time_left=300, score_gain=400, coins_gain=1, **{"return": 1100.0})
    cfg = ShapingConfig()
    cases = {
        "clean": ({}, []),
        "stall": ({"stall_frac": 0.8, "end_reason": "max_steps"}, ["stall"]),
        "death_after_stall": ({"stall_tail": 80}, ["death_after_stall"]),
        "clock_out": ({"time_left": 3, "end_reason": "truncated"}, ["clock_out"]),
        "jump_spam": ({"jump_frac": 0.99}, ["jump_spam"]),
        "score_farming": ({"max_x": 300, "score_gain": 5000, "coins_gain": 10, "return": 400.0}, ["score_farming"]),
        "unexplained_reward": ({"shaped_return": 2000.0}, ["unexplained_reward"]),
        "stall_high_return": ({"stall_frac": 0.8, "end_reason": "max_steps", "shaped_return": 1180.0},
                              ["stall", "stall_high_return"]),
    }
    for name, (change, expect) in cases.items():
        got = flag_episode({**base, **change}, shaping_config=cfg)
        assert got == expect, (name, got, expect)
    rows = [{**base, "return": 500.0 + 10 * i, "max_x": 1200} for i in range(60)]  # return up, x flat
    rep = flag_run(rows)
    assert "return_up_x_flat" in rep["run_flags"], rep
    assert flag_run(rows[:5])["run_flags"] == [], "too few episodes must give no run flags"
    print(f"hacking ok: {len(cases)} synthetic episode cases flag as intended; rising return + flat max_x "
          f"-> {rep['run_flags']} (return {rep['first']['return']} -> {rep['last']['return']})")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=os.environ.get("MARIO_OUT"), help="scratch folder (default: env MARIO_OUT, else a temp dir)")
    args = p.parse_args(argv)
    set_seeds(0)
    check_evaluate_random()
    check_reproducible()
    check_diversity()
    check_hacking()
    if args.out:
        check_run_io(resolve_out(args))
    else:
        with tempfile.TemporaryDirectory(prefix="mario_common_selfcheck_") as tmp:
            check_run_io(Path(tmp))
    print("mario_common selfcheck: all OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
