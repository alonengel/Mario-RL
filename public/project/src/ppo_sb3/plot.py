"""Small learning-curve PNG for one PPO run (also works for any run with the same CSV columns).

    python -m ppo_sb3.plot <run_dir> [--out <png>] [--window 50]
    python public/project/src/ppo_sb3/plot.py <run_dir>

Reads <run_dir>/metrics.csv (one row per training episode: global_step, return, max_x) and, if
present, <run_dir>/eval.csv (train_step + per-episode max_x). Writes <run_dir>/curve.png
(about 100 KB at the default size). Two panels, x = agent steps:
    left   training episodes' max_x (dots) + rolling mean over --window episodes; eval mean max_x
           with min-max range per eval point; stage-1 reference lines (random floor 660, x = 296)
    right  training return (rolling mean) and eval mean return
Uses matplotlib with the file-only Agg backend (no window).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

RANDOM_FLOOR_MAX_X = 661.7   # stage 1, pooled 90 random episodes (baselines-and-pilot.md)
RANDOM_FLOOR_RETURN = 572.8
ALWAYS_RIGHT_X = 296         # the first Goomba


def _read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _rolling(y: np.ndarray, w: int) -> np.ndarray:
    if len(y) == 0:
        return y
    w = max(1, min(w, len(y)))
    c = np.cumsum(np.insert(y.astype(float), 0, 0.0))
    out = np.empty(len(y))
    for i in range(len(y)):  # trailing window, shorter at the start
        lo = max(0, i + 1 - w)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def plot_run(run_dir: Path, png: Path | None = None, window: int = 50, title: str | None = None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir = Path(run_dir)
    png = png or run_dir / "curve.png"
    met = _read(run_dir / "metrics.csv")
    step_key = "global_step" if met and "global_step" in met[0] else "steps"
    steps = np.array([int(r[step_key]) for r in met])
    max_x = np.array([int(r["max_x"]) for r in met])
    ret = np.array([float(r["return"]) for r in met])

    ev_points = []
    if (run_dir / "eval.csv").is_file():
        ev = _read(run_dir / "eval.csv")
        by_step: dict[int, list[dict]] = {}
        for r in ev:
            if r.get("end_reason") != "stop_file":
                by_step.setdefault(int(r["train_step"]), []).append(r)
        for s in sorted(by_step):
            xs = np.array([int(r["max_x"]) for r in by_step[s]])
            rs = np.array([float(r["return"]) for r in by_step[s]])
            ev_points.append((s, xs.mean(), xs.min(), xs.max(), rs.mean()))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4), dpi=90)
    ax1.scatter(steps, max_x, s=3, alpha=0.25, color="#7a9cc6", lw=0, label="train episode")
    ax1.plot(steps, _rolling(max_x, window), color="#1f4e8c", lw=1.6, label=f"train, mean of {window}")
    ax2.plot(steps, _rolling(ret, window), color="#1f4e8c", lw=1.6, label=f"train, mean of {window}")
    if ev_points:
        e = np.array(ev_points)
        ax1.errorbar(e[:, 0], e[:, 1], yerr=[e[:, 1] - e[:, 2], e[:, 3] - e[:, 1]], fmt="o-",
                     color="#c2571a", ms=4, lw=1.2, capsize=3, label="eval mean (min-max)")
        ax2.plot(e[:, 0], e[:, 4], "o-", color="#c2571a", ms=4, lw=1.2, label="eval mean")
    ax1.axhline(RANDOM_FLOOR_MAX_X, color="grey", ls="--", lw=0.9, label="random floor")
    ax1.axhline(ALWAYS_RIGHT_X, color="grey", ls=":", lw=0.9, label="always-right (296)")
    ax2.axhline(RANDOM_FLOOR_RETURN, color="grey", ls="--", lw=0.9, label="random floor")
    ax1.set(xlabel="agent steps", ylabel="max x", title="x-progress")
    ax2.set(xlabel="agent steps", ylabel="return", title="return (default reward)")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3, lw=0.5)
        ax.legend(fontsize=7, loc="upper left")
        ax.ticklabel_format(axis="x", style="sci", scilimits=(3, 3))
    fig.suptitle(title or run_dir.name, fontsize=10)
    fig.tight_layout()
    fig.savefig(png)
    plt.close(fig)
    return png


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dir")
    p.add_argument("--out", default=None, help="PNG path (default: <run_dir>/curve.png)")
    p.add_argument("--window", type=int, default=50)
    p.add_argument("--title", default=None)
    a = p.parse_args(argv)
    png = plot_run(Path(a.run_dir), Path(a.out) if a.out else None, a.window, a.title)
    print(f"wrote {png} ({png.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
