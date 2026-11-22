"""Compare finished runs: one CSV + one Markdown table + one PNG (stage-3 report, any stage).

    python public/project/scripts/analyze_runs.py --out <dir> RUN_DIR [RUN_DIR ...]
    python public/project/scripts/analyze_runs.py --out <dir> shaped=<dir_s0> shaped=<dir_s1> default=<dir_s0> ...

Each RUN_DIR is a run's output folder (or an experiment record) with metrics.csv and, if present,
eval.csv and summary.json, from baseline_ddqn.train or ppo_sb3.train (stage 1, 2 or 3). A
`GROUP=RUN_DIR` argument puts the run into that group; without it the group is the run name
minus its seed suffix (`ppo_shaped_1-1_s2` -> `ppo_shaped_1-1`, `ppo_basic_1-1_s0_pilot100k` ->
`ppo_basic_1-1`). Groups are aggregated over their runs (mean, sample std, n), i.e. over seeds.

Writes ONLY under --out (default: env MARIO_OUT), so it also runs as a compute-node job
(one `python <file.py>` call, no -m, no network, no subprocess; stops early on <out>/STOP):
    comparison.csv   one row per run (all columns below)
    metrics.csv      the same rows (the listener expects a metrics.csv)
    groups.csv       one row per group: mean / std / n of the main metrics
    comparison.md    the group table + the per-run table + notes (paste into a report)
    comparison.png   2x2 curves, x = agent steps: eval mean max_x, eval completion rate,
                     eval default_return, training max_x (rolling mean); thin = one run,
                     thick = group mean (dashed where only some of the group's runs have the point)
    summary.json     inputs, outputs, warnings, status

Metrics per run (stage-2 README section 4, stage-3 README "Protocol"):
- final evaluation = the episodes of the last --final-points eval points (default 3, the stage-2
  PROPOSAL), recomputed from eval.csv so every run is judged the same way: completion rate,
  max_x mean / median / std, share past x = 296 / 1000 / 2000, default_return mean,
  shaped_return mean, stall_frac / jump_frac means, flagged episodes;
- sample efficiency: first eval point with mean max_x >= --x-milestone (default 1000), first eval
  point with a flag, first training episode with a flag; "not reached" is written as
  `>N` (N = the run's last step: censored, never dropped);
- training: episodes, steps, best max_x, mean max_x and default_return of the last --window
  episodes, steps/s, wall time; hacking: summary.json["hacking"] (run flags + episode-flag counts)
  or, if absent, counts of metrics.csv's hack_flags column.

Old runs (before stage 3) have no default_return / shaped_* / stall_frac / jump_frac / hack_flags
columns and no config.reward. They are treated as the default reward (the only one that existed),
so default_return := return; this is noted per run (column `notes`) and in comparison.md. A
missing column gives an empty cell, never a crash. PPO runs with --reward-scale log the unscaled
return, so this also holds for them.

Needs numpy + matplotlib only (no torch, gym or SB3; the PNG uses the file-only Agg backend).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

RANDOM_FLOOR_MAX_X = 661.7   # stage 1, pooled 90 random episodes (baselines-and-pilot.md)
ALWAYS_RIGHT_X = 296         # the first Goomba on 1-1
X_MARKS = (296, 1000, 2000)

# reference categorical palette, fixed order (light surface); a 9th group reuses no hue: it is grey
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OVERFLOW = "#8a8984"
INK, INK2, GRID, SURFACE = "#1b1b19", "#52514e", "#e1e0d9", "#fcfcfb"

# per-run columns, in output order
RUN_COLUMNS = [
    "group", "run", "run_dir", "status", "algo", "variant", "seed", "commit", "total_steps", "train_episodes",
    "eval_points", "final_points", "final_episodes", "final_distinct",
    "completion_rate", "max_x_mean", "max_x_median", "max_x_std",
    "share_x_gt_296", "share_x_gt_1000", "share_x_gt_2000",
    "default_return_mean", "shaped_return_mean", "return_mean", "stall_frac_mean", "jump_frac_mean",
    "flagged_episodes",
    "steps_to_eval_x_milestone", "steps_to_first_eval_flag", "steps_to_first_train_flag",
    "train_best_max_x", "train_last_max_x_mean", "train_last_default_return_mean",
    "train_flag_gets", "hacking_run_flags", "hacking_episode_flags",
    "train_steps_per_s", "wall_time_s", "notes",
]
# metrics aggregated per group (numeric columns only)
GROUP_METRICS = [
    "completion_rate", "max_x_mean", "max_x_median", "share_x_gt_296", "share_x_gt_1000",
    "share_x_gt_2000", "default_return_mean", "shaped_return_mean", "stall_frac_mean",
    "jump_frac_mean", "train_best_max_x", "train_last_max_x_mean", "train_last_default_return_mean",
    "train_steps_per_s",
]
# the short table in comparison.md
MD_GROUP_METRICS = [
    ("completion_rate", "completion"), ("max_x_mean", "max_x mean"), ("max_x_median", "max_x median"),
    ("share_x_gt_1000", "share x>1000"), ("default_return_mean", "default return"),
    ("stall_frac_mean", "stall_frac"), ("jump_frac_mean", "jump_frac"),
    ("train_best_max_x", "train best x"),
]


# ---------------------------------------------------------------- reading
def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _num(v) -> float | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return None if (isinstance(v, float) and math.isnan(v)) else float(v)
    s = str(v).strip()
    if s == "":
        return None
    try:
        x = float(s)
    except ValueError:
        return None
    return None if math.isnan(x) else x


def _col(rows: list[dict], key: str) -> list[float]:
    """Numeric values of one column (missing / empty cells skipped)."""
    out = []
    for r in rows:
        x = _num(r.get(key))
        if x is not None:
            out.append(x)
    return out


def _mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def _std(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return float(np.std(xs, ddof=1)) if len(xs) >= 2 else None


def _has(rows: list[dict], key: str) -> bool:
    return bool(rows) and key in rows[0]


def _step_key(rows: list[dict]) -> str | None:
    for k in ("global_step", "steps"):  # PPO / DDQN metrics.csv
        if _has(rows, k):
            return k
    return None


def cfg_get(cfg: dict, key: str):
    """A config value from summary.json: top level, else config.run / config.agent (PPO, DDQN)."""
    if key in cfg:
        return cfg[key]
    for sub in ("run", "agent", "ppo"):
        d = cfg.get(sub)
        if isinstance(d, dict) and key in d:
            return d[key]
    return None


def default_group(run_name: str) -> str:
    """Run name minus the seed suffix: ppo_shaped_1-1_s2 -> ppo_shaped_1-1; ..._s0_pilot100k too."""
    g = re.sub(r"_s\d+(_.*)?$", "", run_name)
    return g or run_name


def parse_run_arg(arg: str) -> tuple[str | None, Path]:
    # GROUP=DIR; '=' never appears in our run folders, ':' (drive letters) is left alone
    if "=" in arg and not Path(arg).exists():
        g, d = arg.split("=", 1)
        return (g.strip() or None), Path(d)
    return None, Path(arg)


# ---------------------------------------------------------------- per-run analysis
def eval_points(ev: list[dict]) -> "OrderedDict[int, list[dict]]":
    pts: "OrderedDict[int, list[dict]]" = OrderedDict()
    for r in ev:
        s = _num(r.get("train_step"))
        if s is None:
            continue
        pts.setdefault(int(s), []).append(r)
    return OrderedDict(sorted(pts.items()))


def default_returns(rows: list[dict], variant: str) -> list[float]:
    """default_return if logged; for a default-reward run without it (pre-stage-3), return."""
    if _has(rows, "default_return"):
        return _col(rows, "default_return")
    if variant == "default":
        return _col(rows, "return")
    return []


def episode_aggregate(rows: list[dict], variant: str) -> dict:
    xs = _col(rows, "max_x")
    flags = _col(rows, "flag_get")
    out = {
        "final_episodes": len(rows),
        "completion_rate": _mean(flags),
        "max_x_mean": _mean(xs),
        "max_x_median": float(np.median(xs)) if xs else None,
        "max_x_std": _std(xs),
        "default_return_mean": _mean(default_returns(rows, variant)),
        "shaped_return_mean": _mean(_col(rows, "shaped_return")),
        "return_mean": _mean(_col(rows, "return")),
        "stall_frac_mean": _mean(_col(rows, "stall_frac")),
        "jump_frac_mean": _mean(_col(rows, "jump_frac")),
        "flagged_episodes": (sum(1 for r in rows if (r.get("hack_flags") or "").strip())
                             if _has(rows, "hack_flags") else None),
    }
    for m in X_MARKS:
        out[f"share_x_gt_{m}"] = (sum(1 for x in xs if x > m) / len(xs)) if xs else None
    # distinct episodes (the emulator is deterministic): same length + max_x + return = same episode
    sig = {(r.get("length"), r.get("max_x"), r.get("return")) for r in rows}
    out["final_distinct"] = len(sig) if rows else None
    return out


def analyze_run(run_dir: Path, group: str | None, final_points: int, x_milestone: float,
                window: int) -> tuple[dict, dict]:
    """-> (row for comparison.csv, curves for the PNG)."""
    notes: list[str] = []
    summary: dict = {}
    sp = run_dir / "summary.json"
    if sp.is_file():
        try:
            summary = json.loads(sp.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            notes.append(f"summary.json unreadable ({type(e).__name__})")
    else:
        notes.append("no summary.json")
    met = _read_csv(run_dir / "metrics.csv")
    ev = _read_csv(run_dir / "eval.csv")
    if not met:
        notes.append("no metrics.csv rows")
    if not ev:
        notes.append("no eval.csv")

    run_status = str(summary.get("status") or "")
    if summary and run_status != "finished":
        notes.append(f"run status '{run_status or 'unknown'}' (not finished: partial numbers)")
    cfg = summary.get("config") or {}
    reward = cfg.get("reward")
    if isinstance(reward, dict) and reward.get("variant"):
        variant = str(reward["variant"])
    elif isinstance(reward, str):
        variant = reward
    else:
        variant = "default"
        notes.append("pre-stage-3 run: no config.reward, treated as the default reward")
    if not _has(met, "default_return") and variant == "default" and met:
        notes.append("default_return := return (column not logged)")
    rscale = _num(cfg_get(cfg, "reward_scale"))
    if rscale is not None and rscale != 1.0:
        notes.append(f"reward_scale {rscale:g} (logged returns are unscaled)")

    run_name = run_dir.name  # the folder: summary's run_name can be a default name (pilots)
    totals = summary.get("totals") or {}
    sk = _step_key(met)
    last_step = None
    if totals.get("steps") is not None:
        last_step = int(totals["steps"])
    elif sk and met:
        last_step = int(max(_col(met, sk) or [0]))

    pts = eval_points(ev)
    keys = list(pts)
    final_keys = keys[-final_points:] if final_points > 0 else keys
    final_rows = [r for k in final_keys for r in pts[k]]
    agg = episode_aggregate(final_rows, variant) if final_rows else {}

    def censored(step):
        if step is not None:
            return str(int(step))
        return f">{last_step}" if last_step is not None else ""

    milestone = next((k for k in keys if (_mean(_col(pts[k], "max_x")) or 0) >= x_milestone), None)
    first_eval_flag = next((k for k in keys if any((_num(r.get("flag_get")) or 0) > 0 for r in pts[k])), None)
    first_train_flag = None
    if sk:
        fl = [_num(r.get(sk)) for r in met if (_num(r.get("flag_get")) or 0) > 0]
        fl = [x for x in fl if x is not None]
        first_train_flag = min(fl) if fl else None
    else:
        first_train_flag = totals.get("first_train_flag_step", totals.get("first_flag_step"))

    last = met[-window:] if window > 0 else met
    hacking = summary.get("hacking") or {}
    if hacking:
        run_flags = ";".join(hacking.get("run_flags") or []) or "none"
        if hacking.get("run_flags_skipped"):
            run_flags += f" (run flags skipped: {hacking['run_flags_skipped']})"
        counts = hacking.get("episode_flag_counts") or {}
        ep_flags = ";".join(f"{k}:{v}" for k, v in counts.items() if v) or "none"
    elif _has(met, "hack_flags"):
        run_flags = "not judged (re-run: python -m mario_common.hacking <run_dir>)"
        counts: dict[str, int] = {}
        for r in met:
            for f in (r.get("hack_flags") or "").replace(",", ";").split(";"):
                f = f.strip()
                if f:
                    counts[f] = counts.get(f, 0) + 1
        ep_flags = ";".join(f"{k}:{v}" for k, v in sorted(counts.items())) or "none"
    else:
        run_flags = ep_flags = ""  # pre-stage-3: nothing logged
        if met:
            notes.append("no hacking indicators logged")

    git = summary.get("git") or {}
    row = {
        "group": group or default_group(run_name),
        "run": run_name,
        "run_dir": str(run_dir),
        "status": run_status,
        "algo": summary.get("algo", ""),
        "variant": variant,
        "seed": "" if cfg_get(cfg, "seed") is None else cfg_get(cfg, "seed"),
        "commit": (git.get("commit") or "")[:12],
        "total_steps": last_step if last_step is not None else "",
        "train_episodes": len(met),
        "eval_points": len(keys),
        "final_points": len(final_keys),
        "steps_to_eval_x_milestone": censored(milestone) if keys else "",
        "steps_to_first_eval_flag": censored(first_eval_flag) if keys else "",
        "steps_to_first_train_flag": censored(first_train_flag) if met else "",
        "train_best_max_x": max(_col(met, "max_x")) if _col(met, "max_x") else None,
        "train_last_max_x_mean": _mean(_col(last, "max_x")),
        "train_last_default_return_mean": _mean(default_returns(last, variant)),
        "train_flag_gets": int(sum(_col(met, "flag_get"))) if met else None,
        "hacking_run_flags": run_flags,
        "hacking_episode_flags": ep_flags,
        "train_steps_per_s": totals.get("train_steps_per_s", totals.get("steps_per_s")),
        "wall_time_s": totals.get("wall_time_s"),
        "notes": "; ".join(notes),
    }
    row.update(agg)

    # curves
    curve_eval = []
    for k in keys:
        rows = pts[k]
        curve_eval.append((k, _mean(_col(rows, "max_x")), _mean(_col(rows, "flag_get")),
                           _mean(default_returns(rows, variant))))
    train = None
    if sk and met:
        st = np.array([_num(r.get(sk)) or 0.0 for r in met])
        xs = np.array([_num(r.get("max_x")) or 0.0 for r in met])
        order = np.argsort(st, kind="stable")
        train = (st[order], _rolling(xs[order], window))
    return row, {"eval": curve_eval, "train": train}


def _rolling(y: np.ndarray, w: int) -> np.ndarray:
    if len(y) == 0:
        return y.astype(float)
    w = max(1, min(w, len(y)))
    c = np.cumsum(np.insert(y.astype(float), 0, 0.0))
    idx = np.arange(1, len(y) + 1)
    lo = np.maximum(0, idx - w)
    return (c[idx] - c[lo]) / (idx - lo)


# ---------------------------------------------------------------- groups
def group_rows(rows: list[dict]) -> list[dict]:
    groups: "OrderedDict[str, list[dict]]" = OrderedDict()
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    out = []
    for g, rs in groups.items():
        o = {"group": g, "n_runs": len(rs), "runs": ";".join(r["run"] for r in rs),
             "variant": ";".join(sorted({str(r["variant"]) for r in rs}))}
        for m in GROUP_METRICS:
            vals = [_num(r.get(m)) for r in rs]
            vals = [v for v in vals if v is not None]
            o[f"{m}_mean"] = _mean(vals)
            o[f"{m}_std"] = _std(vals)
            o[f"{m}_n"] = len(vals)
        out.append(o)
    return out


# ---------------------------------------------------------------- output
def _fmt(v, digits: int = 3) -> str:
    if v is None or v == "":
        return ""
    if isinstance(v, float):
        if v.is_integer() and abs(v) >= 100:
            return str(int(v))
        return f"{v:.{digits}g}" if abs(v) < 1 else f"{v:.1f}"
    return str(v)


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: _fmt(r.get(c), 6) if isinstance(r.get(c), float) else r.get(c, "")
                        for c in columns})
    os.replace(tmp, path)


def _md_escape(s: str) -> str:
    return str(s).replace("|", "\\|")


def write_markdown(path: Path, rows: list[dict], groups: list[dict], args, png_name: str | None) -> None:
    L = ["# Run comparison", "",
         f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} by "
         "`public/project/scripts/analyze_runs.py`. Final evaluation = the episodes of the last "
         f"{args.final_points} eval point(s) per run. Groups: mean ± sample std over runs "
         "(n in brackets when not every run has the value). Compare reward variants on "
         "`default return` (the 9.1.0 reward, the common scale), never on the training return.", ""]
    head = ["group", "runs"] + [lab for _, lab in MD_GROUP_METRICS]
    L += ["## Groups", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for g in groups:
        cells = [_md_escape(g["group"]), str(g["n_runs"])]
        for m, _ in MD_GROUP_METRICS:
            mu, sd, n = g[f"{m}_mean"], g[f"{m}_std"], g[f"{m}_n"]
            if mu is None:
                cells.append("–")
                continue
            c = _fmt(mu) + (f" ± {_fmt(sd)}" if sd is not None else "")
            if n != g["n_runs"]:
                c += f" (n={n})"
            cells.append(c)
        L.append("| " + " | ".join(cells) + " |")
    run_cols = [("run", "run"), ("variant", "reward"), ("total_steps", "steps"),
                ("final_episodes", "eval eps"), ("completion_rate", "completion"),
                ("max_x_mean", "max_x mean"), ("max_x_median", "median"),
                ("default_return_mean", "default return"), ("shaped_return_mean", "shaped return"),
                ("stall_frac_mean", "stall_frac"), ("jump_frac_mean", "jump_frac"),
                ("steps_to_eval_x_milestone", f"steps to x≥{args.x_milestone:g}"),
                ("steps_to_first_train_flag", "first train flag"),
                ("hacking_run_flags", "hacking (run)"), ("hacking_episode_flags", "hacking (episodes)")]
    L += ["", "## Runs", "", "| " + " | ".join(lab for _, lab in run_cols) + " |",
          "|" + "---|" * len(run_cols)]
    for r in rows:
        L.append("| " + " | ".join(_md_escape(_fmt(r.get(c))) or "–" for c, _ in run_cols) + " |")
    notes = [(r["run"], r["notes"]) for r in rows if r.get("notes")]
    if notes:
        L += ["", "## Notes", ""] + [f"- `{n}`: {t}" for n, t in notes]
    L += ["", "`–` = not logged by that run (e.g. stage-3 columns in older runs). `>N` = not reached "
          "by step N (censored). Hacking flags are heuristics (`mario_common.hacking`): look at the "
          "curves / a video, they are not proof."]
    if png_name:
        L += ["", f"![curves]({png_name})"]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def plot(path: Path, rows: list[dict], curves: list[dict], window: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = list(OrderedDict.fromkeys(r["group"] for r in rows))
    color = {g: (PALETTE[i] if i < len(PALETTE) else OVERFLOW) for i, g in enumerate(groups)}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), dpi=110, facecolor=SURFACE)
    panels = [(axes[0, 0], 1, "Eval mean max_x"), (axes[0, 1], 2, "Eval completion rate"),
              (axes[1, 0], 3, "Eval mean default return (9.1.0 reward)"),
              (axes[1, 1], None, f"Training max_x (rolling mean, {window} episodes)")]
    for ax, idx, title in panels:
        ax.set_facecolor(SURFACE)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel("agent steps")
        if idx in (1, None):
            ax.axhline(RANDOM_FLOOR_MAX_X, color=INK2, linestyle=":", linewidth=1)
            ax.axhline(ALWAYS_RIGHT_X, color=INK2, linestyle="--", linewidth=0.8)
        for g in groups:
            members = [c for r, c in zip(rows, curves) if r["group"] == g]
            if idx is None:
                for c in members:
                    if c["train"] is not None and len(c["train"][0]):
                        ax.plot(c["train"][0], c["train"][1], color=color[g], linewidth=2 if len(members) == 1 else 1,
                                alpha=1.0 if len(members) == 1 else 0.6)
                continue
            by_step: dict[int, list[float]] = {}
            for c in members:
                pts = [(p[0], p[idx]) for p in c["eval"] if p[idx] is not None]
                if not pts:
                    continue
                if len(members) > 1:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color[g], linewidth=1,
                            alpha=0.45)
                for s, v in pts:
                    by_step.setdefault(s, []).append(v)
            if by_step:
                st = sorted(by_step)
                n_full = max(len(v) for v in by_step.values())
                mean = [float(np.mean(by_step[s])) for s in st]
                # solid where every run of the group has the point; dashed where some are missing
                # (a shorter / unfinished run), so a jump in the mean is not mistaken for learning
                full = [m if len(by_step[s]) == n_full else np.nan for s, m in zip(st, mean)]
                ax.plot(st, mean, color=color[g], linewidth=1.2, linestyle="--", alpha=0.8)
                ax.plot(st, full, color=color[g], linewidth=2,
                        marker="o", markersize=4, markeredgecolor=SURFACE, markeredgewidth=1.5)
        if idx == 2:
            ax.set_ylim(-0.03, 1.03)
    handles = [plt.Line2D([], [], color=color[g], linewidth=2, label=f"{g} (n={sum(r['group'] == g for r in rows)})")
               for g in groups]
    handles += [plt.Line2D([], [], color=INK2, linestyle=":", label=f"random floor {RANDOM_FLOOR_MAX_X}"),
                plt.Line2D([], [], color=INK2, linestyle="--", label=f"Always-Right {ALWAYS_RIGHT_X}")]
    fig.legend(handles=handles, loc="upper center", ncol=min(len(handles), 4), frameon=False,
               bbox_to_anchor=(0.5, 0.995))
    fig.text(0.01, 0.005, "thick = group mean at each eval point (dashed: some runs of the group lack that point), thin = one run", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    tmp = path.with_name(path.stem + ".tmp.png")
    fig.savefig(tmp, facecolor=SURFACE)
    plt.close(fig)
    os.replace(tmp, path)


# ---------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run folders, optionally GROUP=FOLDER")
    p.add_argument("--out", default=None, help="output folder (default: env MARIO_OUT)")
    p.add_argument("--final-points", type=int, default=3,
                   help="last N eval points pooled into the final number (0 = all; default 3)")
    p.add_argument("--x-milestone", type=float, default=1000.0,
                   help="eval mean max_x milestone for the sample-efficiency column")
    p.add_argument("--window", type=int, default=100, help="training episodes in the rolling mean / last window")
    p.add_argument("--no-plot", action="store_true", help="skip comparison.png")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out = args.out or os.environ.get("MARIO_OUT")
    if not out:
        print("error: give --out or set MARIO_OUT", file=sys.stderr)
        return 2
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    warnings: list[str] = []
    rows, curves, inputs = [], [], []
    status = "finished"
    for a in args.runs:
        if (out / "STOP").exists():
            status = "stopped"
            warnings.append("STOP file found: remaining runs skipped")
            break
        group, d = parse_run_arg(a)
        if not d.is_dir():
            warnings.append(f"not a folder, skipped: {d}")
            continue
        if not (d / "metrics.csv").is_file() and not (d / "eval.csv").is_file():
            warnings.append(f"no metrics.csv / eval.csv, skipped: {d}")
            continue
        row, curve = analyze_run(d, group, args.final_points, args.x_milestone, args.window)
        rows.append(row)
        curves.append(curve)
        inputs.append({"run": row["run"], "group": row["group"], "dir": str(d)})
    for w in warnings:
        print("warning:", w, file=sys.stderr)
    files = []
    if rows:
        groups = group_rows(rows)
        write_csv(out / "comparison.csv", rows, RUN_COLUMNS)
        write_csv(out / "metrics.csv", rows, RUN_COLUMNS)
        gcols = ["group", "n_runs", "variant", "runs"] + [f"{m}_{s}" for m in GROUP_METRICS
                                                          for s in ("mean", "std", "n")]
        write_csv(out / "groups.csv", groups, gcols)
        png = None
        if not args.no_plot:
            try:
                plot(out / "comparison.png", rows, curves, args.window)
                png = "comparison.png"
            except Exception as e:  # never lose the tables because of the plot
                warnings.append(f"plot failed: {type(e).__name__}: {e}")
        write_markdown(out / "comparison.md", rows, groups, args, png)
        files = ["comparison.csv", "metrics.csv", "groups.csv", "comparison.md"] + ([png] if png else [])
    else:
        status = "failed" if status == "finished" else status
        warnings.append("no usable run folder")
    summary = {
        "tool": "analyze_runs", "status": status, "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": {"final_points": args.final_points, "x_milestone": args.x_milestone,
                     "window": args.window},
        "inputs": inputs, "files": files, "warnings": warnings,
    }
    tmp = out / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, out / "summary.json")
    print(f"{len(rows)} run(s) -> {out} ({', '.join(files) or 'nothing'})")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
