"""Reward-hacking indicators: flag suspicious episodes and runs (HEURISTICS, not proofs).

    python -m mario_common.hacking <run_dir | metrics.csv> [--window 100]      (from public/project/src)
    python public/project/src/mario_common/hacking.py <run_dir>                 (as a file)

Works on the rows of metrics.csv (both trainers) or eval.csv: every column it reads is one of
mario_common.episode_stats.EPISODE_STAT_COLUMNS plus return, length, max_x, flag_get, end_reason.
Rows from a CSV (strings, empty cells) and rows built in memory are both accepted.

Every threshold is a heuristic chosen from the 1-1 numbers we know (stage-3 README "Reward-hacking
risks", stage-1 baselines), not fitted to data. A flag says "look at this episode / run (curves,
video)", never "this is reward hacking". Change them in HackingThresholds and record the values
(flag_run() returns them).

Episode flags (flag_episode):
    stall               length >= min_length and stall_frac >= stall_frac: most steps without a new
                        best x (hesitating before an enemy / standing at a pipe)
    death_after_stall   died (end_reason terminated, no flag) with stall_tail >= stall_tail agent
                        steps (default 60 = one 240-frame stall window): "suicide when stuck"
    clock_out           time_left <= time_left and no flag: ran the in-game clock down
    jump_spam           length >= min_length and jump_frac >= jump_frac
    score_farming       the default reward's score + coin terms (score_gain/100 + 5*coins_gain) are
                        more than farm_share of the x-progress (max_x - X_START) and >= farm_min
    unexplained_reward  the training return is higher than x-progress + completion can explain, by
                        more than unexplained_margin: shaped: progress_coef*(max_x - X_START) +
                        completion_bonus*flag (needs the ShapingConfig); default: (max_x - X_START)
                        + score/coin terms + 15*flag. The shaped progress term is signed, so with
                        the default ShapingConfig this should never fire; it guards new configs
    stall_high_return   stall flag AND the training return >= (what progress + completion explain)
                        - stall_return_slack: a long stall should cost something (shaped: the stall
                        and time terms; default: the clock term), so a stalled episode that still
                        earns its full progress value was paid from somewhere while standing still
Run flags (flag_run, first vs last `window` episodes of the run, at least 2*min_window rows):
    return_up_x_flat         training return rose by > return_rise (relative) while mean max_x
                             changed by < x_flat (relative): "return goes up, success does not"
    shaped_up_default_down   shaped variant: shaped_return rose by > return_rise while
                             default_return fell: optimising our terms at the cost of the env's
    frequent_<flag>          share of the last window's episodes with an episode flag >= flagged_share
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

if __package__ in (None, ""):  # run as a file: put public/project/src on the import path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

X_START = 40  # Mario's x at the start of 1-1 (the reset info's x_pos); other levels differ slightly


@dataclass(frozen=True)
class HackingThresholds:
    # episode flags
    min_length: int = 100            # agent steps; shorter episodes are not judged on shares
    stall_frac: float = 0.7          # share of steps without a new best x
    stall_tail: int = 60             # agent steps without a new best x before a death
    time_left: int = 10              # in-game clock ticks left at the end (400 at the start)
    jump_frac: float = 0.95          # share of right+A actions
    farm_share: float = 0.3          # score/coin reward per unit of x-progress
    farm_min: float = 25.0           # ... and at least this much of it (5 coins)
    unexplained_margin: float = 50.0  # return above what progress + completion explain
    stall_return_slack: float = 0.0  # stall_high_return: return >= explained - this
    # run flags
    window: int = 100                # episodes at the start / end of a run that are compared
    min_window: int = 10             # need at least 2 * min_window episodes for run flags
    return_rise: float = 0.2         # relative rise of a return between the windows
    x_flat: float = 0.05             # relative change of mean max_x below which it is "flat"
    flagged_share: float = 0.25      # frequent_<flag>: share of the last window

    def to_dict(self) -> dict:
        return asdict(self)


EPISODE_FLAGS = ("stall", "death_after_stall", "clock_out", "jump_spam", "score_farming",
                 "unexplained_reward", "stall_high_return")


def _num(v: Any) -> float | None:
    if v is None or v == "":
        return None
    if isinstance(v, bool):
        return float(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _cfg_value(shaping_config: Any, name: str):
    if shaping_config is None:
        return None
    if isinstance(shaping_config, Mapping):
        return shaping_config.get(name)
    return getattr(shaping_config, name, None)


def flag_episode(row: Mapping[str, Any], th: HackingThresholds = HackingThresholds(),
                 shaping_config: Any = None) -> list[str]:
    """Names of the EPISODE_FLAGS that fire for one episode row (empty list = nothing suspicious).

    shaping_config (ShapingConfig or its dict) is only needed for unexplained_reward on shaped rows.
    """
    flags: list[str] = []
    length = _num(row.get("length")) or 0.0
    max_x = _num(row.get("max_x")) or 0.0
    flag = bool(_num(row.get("flag_get")) or 0.0)
    stall_frac, tail = _num(row.get("stall_frac")), _num(row.get("stall_tail"))
    jump_frac, time_left = _num(row.get("jump_frac")), _num(row.get("time_left"))
    score_gain, coins_gain = _num(row.get("score_gain")), _num(row.get("coins_gain"))
    ret = _num(row.get("return"))
    shaped_return = _num(row.get("shaped_return"))
    progress = max(0.0, max_x - X_START)
    farm = (score_gain or 0.0) / 100.0 + 5.0 * (coins_gain or 0.0)

    stalled = length >= th.min_length and stall_frac is not None and stall_frac >= th.stall_frac
    if stalled:
        flags.append("stall")
    if row.get("end_reason") == "terminated" and not flag and tail is not None and tail >= th.stall_tail:
        flags.append("death_after_stall")
    if time_left is not None and time_left <= th.time_left and not flag:
        flags.append("clock_out")
    if length >= th.min_length and jump_frac is not None and jump_frac >= th.jump_frac:
        flags.append("jump_spam")
    if farm >= th.farm_min and farm > th.farm_share * max(progress, 1.0):
        flags.append("score_farming")

    explained = None
    if shaped_return is not None:  # shaped variant: the training return is the shaped return
        coef, bonus = _cfg_value(shaping_config, "progress_coef"), _cfg_value(shaping_config, "completion_bonus")
        if coef is not None and bonus is not None:
            explained = float(coef) * progress + float(bonus) * flag
        ret = shaped_return
    elif ret is not None:          # default variant: progress + score/coins + clipped completion
        explained = progress + farm + 15.0 * flag
    if explained is not None and ret is not None:
        if ret > explained + th.unexplained_margin:
            flags.append("unexplained_reward")
        if stalled and explained > 0 and ret >= explained - th.stall_return_slack:
            flags.append("stall_high_return")
    return flags


def _mean(rows: list[Mapping[str, Any]], key: str) -> float | None:
    vals = [v for v in (_num(r.get(key)) for r in rows) if v is not None]
    return round(statistics.fmean(vals), 4) if vals else None


def _rel(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return round((b - a) / max(abs(a), 1.0), 4)


def flag_run(rows: Iterable[Mapping[str, Any]], th: HackingThresholds = HackingThresholds(),
             shaping_config: Any = None) -> dict:
    """Run-level report over episode rows in training order (stop_file rows are left out).

    Returns {"n_episodes", "run_flags", "episode_flag_counts", "first"/"last" window means,
    "last_window_flag_share", "thresholds", "note"}; episode flags are recomputed from the rows'
    columns (so a CSV written with other thresholds is re-judged with `th`).
    """
    rows = [r for r in rows if r.get("end_reason") != "stop_file"]
    per_ep = [flag_episode(r, th, shaping_config) for r in rows]
    counts = {f: sum(f in fl for fl in per_ep) for f in EPISODE_FLAGS}
    report: dict[str, Any] = {
        "n_episodes": len(rows), "run_flags": [], "episode_flag_counts": counts,
        "thresholds": th.to_dict(),
        "note": "heuristics (mario_common.hacking): a flag means 'look at the curves / a video', not proof",
    }
    if len(rows) < 2 * th.min_window:
        report["run_flags_skipped"] = f"fewer than {2 * th.min_window} episodes"
        return report
    w = min(th.window, len(rows) // 2)
    first, last = rows[:w], rows[-w:]
    keys = ("return", "default_return", "shaped_return", "max_x", "flag_get", "stall_frac", "jump_frac")
    report["window"] = w
    report["first"] = {k: _mean(first, k) for k in keys}
    report["last"] = {k: _mean(last, k) for k in keys}
    f, l = report["first"], report["last"]
    rise, x_change = _rel(f["return"], l["return"]), _rel(f["max_x"], l["max_x"])
    report["return_rise"], report["max_x_change"] = rise, x_change
    if rise is not None and x_change is not None and rise > th.return_rise and abs(x_change) < th.x_flat:
        report["run_flags"].append("return_up_x_flat")
    s_rise = _rel(f["shaped_return"], l["shaped_return"])
    if (s_rise is not None and s_rise > th.return_rise and None not in (f["default_return"], l["default_return"])
            and l["default_return"] < f["default_return"]):
        report["run_flags"].append("shaped_up_default_down")
    share = {fl: round(sum(fl in e for e in per_ep[-w:]) / w, 4) for fl in EPISODE_FLAGS}
    report["last_window_flag_share"] = share
    report["run_flags"] += [f"frequent_{fl}" for fl, s in share.items() if s >= th.flagged_share]
    return report


def read_rows(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.is_dir():
        path = path / "metrics.csv"
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("path", help="run folder (reads metrics.csv) or a CSV file")
    p.add_argument("--window", type=int, default=HackingThresholds.window)
    args = p.parse_args(argv)
    path = Path(args.path)
    shaping_config = None
    summary = (path if path.is_dir() else path.parent) / "summary.json"
    if summary.is_file():  # use the run's own ShapingConfig if it recorded one
        cfg = json.loads(summary.read_text(encoding="utf-8")).get("config", {})
        shaping_config = (cfg.get("reward") or {}).get("shaping_config")
    report = flag_run(read_rows(path), HackingThresholds(window=args.window), shaping_config)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
