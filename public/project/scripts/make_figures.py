"""Make the final-report figures (stage 5) from experiment records and, optionally, raw run folders.

    python public/project/scripts/make_figures.py --out public/reports/final/figures
    python public/project/scripts/make_figures.py --out public/reports/final/figures \
        --runs-root <runs folder outside the repo, e.g. ../runs>

Inputs (read-only; nothing is ever written outside --out):
- --experiments (default: public/experiments next to this script): committed experiment records.
- --runs-root (optional): raw run folders. Any folder with summary.json + metrics.csv (trainer runs:
  baseline_ddqn.train, ppo_sb3.train, eval_baselines.py) or summary.json with a "generalization"
  block (generalization.evaluate_levels) is a run. Folders named `selfcheck` are skipped. When the
  same run appears as a record and as a raw folder (same run_name + started_at) the record wins.

Both trainers are read through one normaliser: DDQN `metrics.csv` has a `steps` column, PPO's has
`global_step` (8 interleaved envs, sorted here); stage-3 columns (default_return, jump_frac, ...)
are optional; a missing column never crashes, it only drops what needs it.

Figures (PNG, 300 dpi, single column = 8.5 cm wide, Arial-like 7.5 pt; one shared style):
  fig_baselines        stage 1: max_x per non-learning policy on 1-1 (episodes + mean/median)
  fig_ddqn_pilot       stage 1: 100k DDQN pilot, max_x per episode + moving average; epsilon panel
  fig_learning_curves  stage 2 main runs: training max_x moving average vs agent steps, per
                       algorithm, seed mean + min-max band (whatever finished runs exist)
  fig_eval_curves      stage 2 main runs: evaluation mean max_x vs agent steps
  fig_ppo_stability    stage 2 main PPO runs: policy entropy and approx-KL vs steps (collapse check)
  fig_shaping          stage 3: default vs shaped reward (training max_x + final eval per seed)
  fig_generalization   stage 4: 1-1 vs 1-2 eval max_x, grouped bars for DDQN final, PPO
                       deterministic, PPO sampled, random, always-right (error bars = std over
                       seeds), from the stage-4 record's eval_levels.csv (checked against summary.json)
A figure without data is not drawn; it is listed in the manifest as "pending" with the reason.

Outputs under --out: <figure>.png and figures_manifest.json (inputs, status, the numbers each
figure shows, size, caption draft). Runs with fewer than 3 seeds are labelled "preliminary".

Needs numpy, pandas, matplotlib (Agg backend). No torch / gym / SB3, no network, no subprocess.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_EXPERIMENTS = REPO_ROOT / "public" / "experiments"

# ---- style -------------------------------------------------------------------------------------
# Fixed categorical order (same palette as analyze_runs.py). The colour follows the entity:
# DDQN is always slot 0, PPO slot 1, default reward slot 2, shaped reward slot 3.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
ENTITY_COLOR = {"ddqn": PALETTE[0], "ppo": PALETTE[1], "default": PALETTE[2], "shaped": PALETTE[3],
                "1-1": PALETTE[0], "1-2": PALETTE[6]}
INK, INK2, MUTED, GRID, SURFACE = "#1b1b19", "#52514e", "#8a8984", "#e1e0d9", "#ffffff"
REF_COLOR = "#52514e"
COL_W_IN = 8.5 / 2.54  # single report column, 8.5 cm
DPI = 300
MAX_BYTES = 400 * 1024

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "lines.linewidth": 1.2, "pdf.fonttype": 42,
})


# ---- small helpers -----------------------------------------------------------------------------
def git_head(repo: Path) -> str | None:
    """HEAD commit read from .git without a git process (None if unavailable)."""
    try:
        head = (repo / ".git" / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head
        ref = head.split(" ", 1)[1]
        p = repo / ".git" / ref
        if p.exists():
            return p.read_text().strip()
        packed = repo / ".git" / "packed-refs"
        if packed.exists():
            for line in packed.read_text().splitlines():
                if line.endswith(" " + ref):
                    return line.split(" ")[0]
    except OSError:
        pass
    return None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def read_json(path: Path) -> dict | None:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def read_csv(path: Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(path) if path.exists() and path.stat().st_size > 0 else None
    except (OSError, ValueError, pd.errors.EmptyDataError):
        return None


def short_device(name: str | None) -> str:
    if not name:
        return "unknown device"
    return re.sub(r"^(NVIDIA\s+)?(GeForce\s+)?", "", name).replace("AMD Radeon ", "").strip()


def rel(p: Path) -> str:
    """Repo-relative path for records, absolute for raw runs (raw runs live outside the repo)."""
    try:
        return Path(p).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(p)


def rnd(x, n=1):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


def ref_line(ax, y, label, style="--"):
    ax.axhline(y, color=REF_COLOR, lw=0.8, ls=style, zorder=1)
    ax.annotate(label, xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(-2, 2),
                textcoords="offset points", ha="right", va="bottom", fontsize=6, color=INK2,
                bbox=dict(boxstyle="square,pad=0.1", fc=SURFACE, ec="none", alpha=1.0), zorder=6)


def kfmt(ax):
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v / 1e6:g}M" if abs(v) >= 1e6 else (f"{v / 1e3:g}k" if v else "0")))


# ---- run discovery -----------------------------------------------------------------------------
class Run:
    """One run folder (record or raw), normalised across DDQN / PPO / baseline / generalization."""

    def __init__(self, path: Path, summary: dict, source: str):
        self.path, self.summary, self.source = path, summary, source
        cfg = summary.get("config") or {}
        run_cfg = cfg.get("run") or {}
        algo_txt = str(summary.get("algo") or summary.get("stage") or "").lower()
        if "generalization" in summary:
            self.kind = "generalization"
        elif "ppo" in algo_txt:
            self.kind = "ppo"
        elif "ddqn" in algo_txt or "dqn" in algo_txt:
            self.kind = "ddqn"
        elif "baseline" in algo_txt or "policies" in summary:
            self.kind = "baselines"
        else:
            self.kind = "unknown"
        self.run_name = summary.get("run_name") or path.name
        self.folder = path.name
        self.status = summary.get("status")
        self.started_at = summary.get("started_at")
        self.seed = run_cfg.get("seed")
        self.total_steps = run_cfg.get("total_steps")
        self.commit = (summary.get("git") or {}).get("commit")
        reward = cfg.get("reward") or {}
        self.variant = reward.get("variant") or run_cfg.get("reward") or "default"
        self.reward_scale = run_cfg.get("reward_scale", 1.0)
        self.device = short_device((summary.get("device") or {}).get("name"))
        parts = [p.lower() for p in path.parts]
        stage = next((p for p in parts if re.match(r"stage-\d", p)), "")
        self.stage = int(stage[6]) if stage else None
        self.pilot = "pilot" in self.folder.lower() or "check" in self.folder.lower() \
            or "probe" in str(path).lower()

    @property
    def key(self):
        return (self.run_name, self.started_at, self.folder if self.started_at is None else "")

    def metrics(self) -> pd.DataFrame | None:
        """Training episodes with a common `step` column (agent steps at episode end), sorted."""
        df = read_csv(self.path / "metrics.csv")
        if df is None:
            return None
        if "global_step" in df.columns:
            df = df.rename(columns={"global_step": "step"})
        elif "steps" in df.columns:
            df = df.rename(columns={"steps": "step"})
        else:
            return df  # baselines: no step axis
        return df.sort_values("step", kind="stable").reset_index(drop=True)

    def eval_points(self) -> pd.DataFrame | None:
        """One row per evaluation point: train_step, n, max_x mean/median, completion."""
        df = read_csv(self.path / "eval.csv")
        if df is None or "train_step" not in df.columns or "max_x" not in df.columns:
            return None
        g = df.groupby("train_step")
        out = pd.DataFrame({
            "n": g.size(),
            "max_x_mean": g["max_x"].mean(),
            "max_x_median": g["max_x"].median(),
            "completion": g["flag_get"].mean() if "flag_get" in df.columns else np.nan,
        }).reset_index()
        return out

    def progress(self) -> pd.DataFrame | None:
        return read_csv(self.path / "progress.csv")


def discover(root: Path, source: str) -> list[Run]:
    runs: list[Run] = []
    if not root or not root.exists():
        return runs
    for dirpath, dirnames, filenames in os.walk(root):
        # never follow the workspace junction loop, never read self-check scratch runs
        dirnames[:] = [d for d in dirnames if d.lower() not in ("selfcheck", "claude-workspace",
                                                                "__pycache__", ".git")]
        if "summary.json" not in filenames:
            continue
        s = read_json(Path(dirpath) / "summary.json")
        if not s:
            continue
        if "metrics.csv" in filenames or "generalization" in s:
            runs.append(Run(Path(dirpath), s, source))
    return runs


def merge_runs(records: list[Run], raw: list[Run]) -> list[Run]:
    seen = {r.key for r in records}
    return records + [r for r in raw if r.key not in seen]


# ---- figure registry ---------------------------------------------------------------------------
class Figures:
    def __init__(self, out: Path):
        self.out = out
        self.items: list[dict] = []

    def pending(self, fid: str, reason: str, needs: str):
        self.items.append({"id": fid, "status": "pending", "reason": reason, "needs": needs})
        print(f"[pending] {fid}: {reason}")

    def save(self, fig, fid: str, caption: str, sources: list[Run | Path], numbers: dict,
             notes: list[str] | None = None):
        path = self.out / f"{fid}.png"
        fig.savefig(path, dpi=DPI)
        plt.close(fig)
        size = path.stat().st_size
        if size > MAX_BYTES:  # fall back to a palette PNG (lossless for these flat colours)
            try:
                from PIL import Image
                Image.open(path).convert("RGB").quantize(colors=128).save(path, optimize=True)
                size = path.stat().st_size
            except ImportError:
                pass
        src = []
        for s in sources:
            if isinstance(s, Run):
                src.append({"run": s.run_name, "folder": s.folder, "path": rel(s.path),
                            "source": s.source, "status": s.status, "seed": s.seed,
                            "total_steps": s.total_steps, "commit": s.commit, "device": s.device})
            else:
                src.append({"path": rel(Path(s)), "sha256_16": sha256(Path(s))})
        self.items.append({"id": fid, "status": "made", "file": path.name, "bytes": size,
                           "size_ok": size <= MAX_BYTES, "dpi": DPI, "width_cm": 8.5,
                           "caption_draft": caption, "sources": src, "numbers": numbers,
                           "notes": notes or []})
        print(f"[made]    {fid}: {path.name} ({size / 1024:.0f} KB)")


# ---- stage 1 -----------------------------------------------------------------------------------
def load_baselines(runs: list[Run]) -> tuple[dict, list[Run]]:
    """Episodes per (policy, seed) from the stage-1 baseline runs (record copies preferred)."""
    eps: dict[tuple[str, int], pd.DataFrame] = {}
    used = []
    for r in runs:
        if r.kind != "baselines":
            continue
        df = r.metrics()
        if df is None or "policy" not in df.columns:
            continue
        used.append(r)
        for (pol, seed), d in df.groupby(["policy", "seed"]):
            eps.setdefault((pol, int(seed)), d)
    return eps, used


def floor_numbers(eps: dict) -> dict:
    rnd_x = pd.concat([d["max_x"] for (p, _), d in eps.items() if p == "random"]) \
        if any(p == "random" for p, _ in eps) else pd.Series(dtype=float)
    ar = [d["max_x"] for (p, _), d in eps.items() if p == "always_right"]
    return {
        "random_pooled_mean": rnd(rnd_x.mean()) if len(rnd_x) else None,
        "random_pooled_n": int(len(rnd_x)),
        "always_right_x": rnd(pd.concat(ar).mean(), 0) if ar else None,
    }


def fig_baselines(F: Figures, eps: dict, used: list[Run]):
    if not eps:
        return F.pending("fig_baselines", "no stage-1 baseline runs found",
                         "experiments/stage-1-baseline/*baselines*/s*/metrics.csv")
    labels = {"random": "Random", "always_right": "Always-\nRight",
              "always_right_jump": "Always-\nRight\n+Jump"}
    cats = []
    for (pol, seed), d in sorted(eps.items(), key=lambda kv: (kv[0][0] != "random", kv[0])):
        cats.append((f"{labels.get(pol, pol)}\ns{seed}" if pol == "random" else labels.get(pol, pol),
                     d["max_x"].to_numpy(), pol))
    rx = [c for c in cats if c[2] == "random"]
    if len(rx) > 1:
        cats.insert(len(rx), (f"Random\npooled", np.concatenate([c[1] for c in rx]), "random_pooled"))
    fig, ax = plt.subplots(figsize=(COL_W_IN, 2.3), constrained_layout=True)
    rng = np.random.default_rng(0)  # jitter only
    nums = {}
    for i, (lab, x, pol) in enumerate(cats):
        color = PALETTE[0] if pol.startswith("random") else MUTED
        ax.bar(i, x.mean(), width=0.62, color=color, alpha=0.28 if pol != "random_pooled" else 0.45,
               edgecolor="none", zorder=2)
        ax.scatter(i + rng.uniform(-0.2, 0.2, len(x)), x, s=5, color=color, alpha=0.75, lw=0, zorder=3)
        ax.plot([i - 0.31, i + 0.31], [np.median(x)] * 2, color=INK, lw=0.8, ls=":", zorder=4)
        ax.text(i, x.max() + 40, f"{x.mean():.0f}", ha="center", va="bottom", fontsize=6.5, color=INK)
        nums[lab.replace("\n", " ")] = {"n": int(len(x)), "max_x_mean": rnd(x.mean()),
                                        "max_x_median": rnd(float(np.median(x))),
                                        "max_x_max": int(x.max()), "completion": 0.0}
    ax.set_xticks(range(len(cats)), [c[0] for c in cats])
    ax.set_ylabel("max x-progress per episode")
    ax.set_ylim(0, max(c[1].max() for c in cats) * 1.15)
    ax.grid(axis="x", visible=False)
    F.save(fig, "fig_baselines",
           "Non-learning floor on 1-1 (stage 1, 30 episodes per policy and seed, no completion). "
           "Dots: episodes; bar and number: mean; dotted line: median. The fixed policies replay one "
           "identical episode (deterministic emulator) and die at the first Goomba (x = 296).",
           used, nums)


def fig_ddqn_pilot(F: Figures, runs: list[Run], floor: dict, window: int):
    cands = [r for r in runs if r.kind == "ddqn" and r.stage == 1 and r.status == "finished"]
    cands = [r for r in cands if (r.metrics() is not None)]
    if not cands:
        return F.pending("fig_ddqn_pilot", "no finished stage-1 DDQN run found",
                         "experiments/stage-1-baseline/*ddqn-pilot*/metrics.csv")
    r = max(cands, key=lambda r: r.total_steps or 0)
    m = r.metrics()
    w = 20  # the record's own plot uses a 20-episode window; keep it so the two agree
    ma = m["max_x"].rolling(w, min_periods=w).mean()
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(COL_W_IN, 2.8), sharex=True, constrained_layout=True,
                                  gridspec_kw={"height_ratios": [3, 1]})
    ax.scatter(m["step"], m["max_x"], s=3, color=PALETTE[0], alpha=0.3, lw=0, label="episode")
    ax.plot(m["step"], ma, color=PALETTE[0], lw=1.4, label=f"{w}-episode mean")
    if floor.get("random_pooled_mean"):
        ref_line(ax, floor["random_pooled_mean"], f"random floor {floor['random_pooled_mean']:.0f}")
    if floor.get("always_right_x"):
        ref_line(ax, floor["always_right_x"], "always-right 296", ":")
    burn = (r.summary.get("config", {}).get("agent", {}) or {}).get("burnin")
    if burn:
        for a in (ax, ax2):
            a.axvline(burn, color=MUTED, lw=0.6, ls="-.")
        ax.annotate("burn-in ends", xy=(burn, 0.80), xycoords=("data", "axes fraction"),
                    xytext=(3, 0), textcoords="offset points", fontsize=6, color=INK2, va="bottom")
    ax.set_ylabel("max x-progress")
    ax.legend(loc="upper right", ncol=2, handletextpad=0.3, columnspacing=1.0)
    if "epsilon" in m.columns:
        ax2.plot(m["step"], m["epsilon"], color=INK2, lw=1.0)
        ax2.set_ylabel("epsilon")
        ax2.set_ylim(0, 1.05)
    ax2.set_xlabel("agent steps")
    kfmt(ax2)
    last = m.tail(100)
    nums = {"run": r.folder, "episodes": int(len(m)), "flags": int(m.get("flag_get", pd.Series([0])).sum()),
            "last100_max_x_mean": rnd(last["max_x"].mean()),
            "last100_share_gt_1000": rnd((last["max_x"] > 1000).mean(), 2),
            "best_max_x": int(m["max_x"].max()), "window": w}
    F.save(fig, "fig_ddqn_pilot",
           f"Stage-1 Double DQN pilot on 1-1 (100k agent steps, 1 seed, {r.device}). Top: max "
           f"x-progress per training episode and its {w}-episode moving mean, with the random floor "
           "and Always-Right. Bottom: exploration epsilon (decayed to 0.1 by step 80k).",
           [r], nums)


# ---- stage 2 -----------------------------------------------------------------------------------
def main_runs(runs: list[Run], stage: int, min_steps: int, include_running: bool, skipped: list):
    out = []
    for r in runs:
        if r.stage != stage or r.kind not in ("ddqn", "ppo"):
            continue
        if (r.total_steps or 0) < min_steps or r.pilot:
            continue
        if r.status != "finished" and not include_running:
            skipped.append({"run": r.folder, "path": rel(r.path), "status": r.status,
                            "why": "not finished (use --include-running to plot it)"})
            continue
        out.append(r)
    return out


def algo_label(algo: str, rs: list[Run]) -> str:
    name = {"ddqn": "Double DQN", "ppo": "PPO"}.get(algo, algo)
    n = len({r.seed for r in rs})
    devs = sorted({r.device for r in rs})
    if n < 3:
        return f"{name} (preliminary, {n} seed{'s' if n != 1 else ''}, {', '.join(devs)})"
    return f"{name} ({n} seeds)"


def band_on_grid(series: list[tuple[np.ndarray, np.ndarray]], n=400):
    """Interpolate each (x, y) onto a common grid; mean/min/max where every run has data."""
    lo = max(x.min() for x, _ in series)
    hi = min(x.max() for x, _ in series)
    grid = np.linspace(lo, hi, n)
    ys = np.vstack([np.interp(grid, x, y) for x, y in series])
    return grid, ys.mean(0), ys.min(0), ys.max(0)


def fig_learning_curves(F: Figures, mains: list[Run], floor: dict, window: int):
    if not mains:
        return F.pending("fig_learning_curves", "no finished stage-2 main run (>= min steps) found",
                         "runs/stage-2-dqn-vs-ppo/<algo>_default_1-1_s{0,1,2}/metrics.csv")
    fig, ax = plt.subplots(figsize=(COL_W_IN, 2.4), constrained_layout=True)
    nums, used = {}, []
    for algo in ("ddqn", "ppo"):
        rs = [r for r in mains if r.kind == algo]
        series = []
        for r in rs:
            m = r.metrics()
            if m is None or "step" not in m.columns:
                continue
            y = m["max_x"].rolling(window, min_periods=window).mean()
            ok = y.notna()
            series.append((m.loc[ok, "step"].to_numpy(float), y[ok].to_numpy(float)))
            used.append(r)
            nums[f"{algo}_s{r.seed}"] = {
                "last_window_max_x_mean": rnd(m["max_x"].tail(window).mean()),
                "best_max_x": int(m["max_x"].max()),
                "train_flags": int(m["flag_get"].sum()) if "flag_get" in m.columns else None,
                "episodes": int(len(m)), "steps": int(m["step"].max())}
        if not series:
            continue
        c = ENTITY_COLOR[algo]
        lab = algo_label(algo, rs)
        if len(series) == 1:
            ax.plot(*series[0], color=c, lw=1.3, label=lab)
        else:
            g, mu, lo, hi = band_on_grid(series)
            ax.fill_between(g, lo, hi, color=c, alpha=0.18, lw=0)
            ax.plot(g, mu, color=c, lw=1.3, label=lab + ", mean, min-max band")
    if floor.get("random_pooled_mean"):
        ref_line(ax, floor["random_pooled_mean"], f"random floor {floor['random_pooled_mean']:.0f}")
    if floor.get("always_right_x"):
        ref_line(ax, floor["always_right_x"], "always-right 296", ":")
    ax.set_xlabel("agent steps")
    ax.set_ylabel(f"training max x ({window}-episode mean)")
    kfmt(ax)
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.08))
    F.save(fig, "fig_learning_curves",
           f"Stage 2, 1-1, default reward: training-episode max x-progress ({window}-episode moving "
           "mean) vs agent steps. Training episodes use the behaviour policy (PPO samples its "
           "policy; DDQN is epsilon-greedy). Fewer than 3 seeds is labelled preliminary.",
           used, nums)


def eval_reference(runs: list[Run]) -> dict:
    """Random / always-right under the stage-2 evaluation protocol, from a stage-4 summary.

    When several finished evaluations measured the same reference, the one with the most episodes
    wins (ties: committed record before raw folder), so the 30-episode main-checkpoint run replaces
    the 10-episode evaluator check."""
    ref = {}
    for r in runs:
        if r.kind != "generalization" or r.status not in (None, "finished"):
            continue
        for row in r.summary.get("results", []) or []:
            lab = next((n for n in ("always_right", "random")
                        if n in (row.get("policy_mode"), row.get("algo"))
                        or str(row.get("label", "")).endswith("/" + n)), None)
            if not lab:
                continue
            agg = row.get("aggregate") or {}
            key, n = (lab, row.get("level")), agg.get("n_episodes") or 0
            old = ref.get(key)
            better = old is None or n > (old[1] or 0) or (
                n == (old[1] or 0) and r.source == "record" and old[2].source != "record")
            if better:
                ref[key] = (agg.get("max_x_mean"), n, r)
    return ref


def fig_eval_curves(F: Figures, mains: list[Run], floor: dict, refs: dict, final_points: int):
    if not mains:
        return F.pending("fig_eval_curves", "no finished stage-2 main run with eval.csv found",
                         "runs/stage-2-dqn-vs-ppo/<algo>_default_1-1_s{0,1,2}/eval.csv")
    fig, ax = plt.subplots(figsize=(COL_W_IN, 2.4), constrained_layout=True)
    nums, used, last_lo = {}, [], None
    for algo in ("ddqn", "ppo"):
        rs = [r for r in mains if r.kind == algo]
        pts = []
        for r in rs:
            e = r.eval_points()
            if e is None or e.empty:
                continue
            used.append(r)
            pts.append(e)
            fin = e.tail(final_points)
            last_lo = fin["train_step"].min() if last_lo is None else min(last_lo, fin["train_step"].min())
            nums[f"{algo}_s{r.seed}"] = {
                "points": int(len(e)), "episodes_per_point": int(e["n"].median()),
                "max_x_mean_by_point": {int(s): rnd(v) for s, v in zip(e["train_step"], e["max_x_mean"])},
                "best_point_max_x_mean": rnd(e["max_x_mean"].max()),
                "final_window_points": [int(s) for s in fin["train_step"]],
                "final_window_max_x_mean": rnd((fin["max_x_mean"] * fin["n"]).sum() / fin["n"].sum()),
                "completion_any": float(e["completion"].max())}
        if not pts:
            continue
        c = ENTITY_COLOR[algo]
        lab = algo_label(algo, rs).replace(" seeds)", " seeds, " + ("greedy)" if algo == "ddqn"
                                                                  else "deterministic)"))
        if len(pts) == 1:
            ax.plot(pts[0]["train_step"], pts[0]["max_x_mean"], color=c, lw=1.2, marker="o", ms=2.8,
                    label=lab)
        else:
            series = [(p["train_step"].to_numpy(float), p["max_x_mean"].to_numpy(float)) for p in pts]
            g, mu, lo, hi = band_on_grid(series, n=200)
            ax.fill_between(g, lo, hi, color=c, alpha=0.18, lw=0)
            ax.plot(g, mu, color=c, lw=1.2, label=lab)  # caption: line = seed mean, band = min-max
    rr = refs.get(("random", "1-1"))
    if rr and rr[0] is not None:
        ref_line(ax, rr[0], f"random, eval protocol {rr[0]:.0f} (n={rr[1]})")
        used.append(rr[2])
        nums["random_eval_protocol_1-1"] = rr[0]
    elif floor.get("random_pooled_mean"):
        ref_line(ax, floor["random_pooled_mean"], f"random floor {floor['random_pooled_mean']:.0f} (stage 1)")
    ar = refs.get(("always_right", "1-1"))
    if ar and ar[0] is not None:
        ref_line(ax, ar[0], f"always-right, eval protocol {ar[0]:.0f}", ":")
        nums["always_right_eval_protocol_1-1"] = ar[0]
    if last_lo is not None:
        ax.axvspan(last_lo - 25_000, ax.get_xlim()[1], color=GRID, alpha=0.5, lw=0, zorder=0)
        # bottom of the band: below the always-right line and right of the lower-left legend
        ax.annotate(f"final window\n(last {final_points} points)", xy=(last_lo - 20_000, 0.02),
                    xycoords=("data", "axes fraction"), fontsize=6, color=INK2, ha="left", va="bottom")
    ax.set_xlabel("agent steps")
    ax.set_ylabel("eval mean max x (10 episodes)")
    kfmt(ax)
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower left")
    flagged = [k for k, v in nums.items() if isinstance(v, dict) and (v.get("completion_any") or 0) > 0]
    flag_txt = ("No evaluation episode reached the flag." if not flagged else
                "Evaluation points with at least one flag: " + ", ".join(
                    f"{k} at {', '.join(str(s) for s, c in zip(*_flag_points(mains, k)) if c > 0)} steps"
                    for k in flagged) + ".")
    F.save(fig, "fig_eval_curves",
           "Stage 2, 1-1: evaluation every 50k agent steps (10 episodes, eps 0.05, mixed random "
           "start 0-30 steps, eval seed 1000; PPO deterministic=True, DDQN greedy). "
           f"{flag_txt} Reference lines use the same evaluation protocol.",
           used, nums)


def _flag_points(mains: list[Run], key: str):
    """(train_steps, completion) of the run named by a manifest key such as 'ddqn_s0'."""
    algo, seed = key.split("_s")
    for r in mains:
        if r.kind == algo and str(r.seed) == seed:
            e = r.eval_points()
            if e is not None:
                return list(e["train_step"].astype(int)), list(e["completion"].fillna(0))
    return [], []


def fig_ppo_stability(F: Figures, mains: list[Run]):
    rs = [r for r in mains if r.kind == "ppo" and r.progress() is not None]
    if not rs:
        return F.pending("fig_ppo_stability", "no finished stage-2 main PPO run with progress.csv",
                         "runs/stage-2-dqn-vs-ppo/ppo_default_1-1_s*/progress.csv")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL_W_IN, 2.9), sharex=True, constrained_layout=True)
    nums = {}
    # one shade of the PPO hue per seed (dark -> light), so seeds stay apart in print
    shades = [ENTITY_COLOR["ppo"], "#a8461c", "#f4a582", "#6b2a0e"]
    rs = sorted(rs, key=lambda r: (r.seed is None, r.seed))
    for i, r in enumerate(rs):
        p = r.progress()
        if "train/entropy_loss" not in p.columns:
            continue
        c = shades[i % len(shades)]
        x = p["time/total_timesteps"]
        ent = -p["train/entropy_loss"]
        a1.plot(x, ent, color=c, lw=0.8, alpha=0.9 if len(rs) == 1 else 0.75,
                label=f"seed {r.seed}")
        if "train/approx_kl" in p.columns:
            a2.plot(x, p["train/approx_kl"].clip(lower=1e-9), color=c, lw=0.6,
                    alpha=0.8 if len(rs) == 1 else 0.6)
        imin = ent.idxmin()
        ikl = p["train/approx_kl"].idxmax() if "train/approx_kl" in p.columns else None
        nums[f"ppo_s{r.seed}"] = {
            "entropy_first_update": rnd(ent.dropna().iloc[0], 3),
            "entropy_min": float(f"{ent.min():.3g}"), "entropy_min_step": int(x[imin]),
            "entropy_final": rnd(ent.iloc[-1], 3),
            "updates_with_entropy_below_0.1": int((ent < 0.1).sum()),
            "approx_kl_max": rnd(p["train/approx_kl"].max(), 3) if ikl is not None else None,
            "approx_kl_max_step": int(x[ikl]) if ikl is not None else None,
            "clip_fraction_at_kl_max": rnd(p.loc[ikl, "train/clip_fraction"], 3) if ikl is not None else None,
            "value_loss_median": rnd(p["train/value_loss"].median(), 0) if "train/value_loss" in p else None}
    a1.axhline(math.log(2), color=REF_COLOR, lw=0.8, ls="--")
    a1.annotate("max = ln 2 (uniform over 2 actions)", xy=(1.0, math.log(2)),
                xycoords=("axes fraction", "data"), xytext=(-2, -2), textcoords="offset points",
                ha="right", va="top", fontsize=6, color=INK2)
    a1.set_ylabel("policy entropy (nats)")
    a1.set_ylim(0, 0.8 if len(rs) == 1 else 0.95)  # headroom for the seed legend above ln 2
    if len(rs) > 1:
        a1.legend(loc="upper left", bbox_to_anchor=(0.12, 1.0), ncol=len(rs), fontsize=6,
                  handlelength=1.2, columnspacing=0.8)
    a2.set_yscale("log")
    a2.set_ylabel("approx. KL")
    a2.set_xlabel("agent steps")
    a2.set_xscale("symlog", linthresh=5e4)
    a2.set_xlim(0, max(r.total_steps or 0 for r in rs) * 1.02)
    a2.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0, 1e4, 2e4, 5e4, 2e5, 5e5, 1e6]))
    kfmt(a2)
    lab = algo_label("ppo", rs)
    a1.set_title(lab, loc="left", fontsize=7, color=INK2)
    F.save(fig, "fig_ppo_stability",
           "PPO stability at the unscaled default reward (stage 2, 1-1). Top: policy entropy per "
           "update; bottom: approximate KL between successive policies (log scale). x axis is linear "
           "up to 50k steps and logarithmic after, to show the early collapse.",
           rs, nums)


# ---- stage 3 -----------------------------------------------------------------------------------
def fig_shaping(F: Figures, runs: list[Run], window: int, final_points: int, include_running: bool):
    rs = [r for r in runs if r.stage == 3 and r.kind in ("ddqn", "ppo")
          and (r.status == "finished" or include_running)]
    variants = sorted({r.variant for r in rs})
    if not rs or not {"default", "shaped"} <= set(variants):
        return F.pending("fig_shaping", "no finished stage-3 runs of both variants (default, shaped)",
                         "experiments/stage-3-reward-shaping/** or runs/stage-3-reward-shaping/*")
    algos = sorted({r.kind for r in rs})
    pilot = all(r.pilot or (r.total_steps or 0) < 500_000 for r in rs)
    budget = max(r.total_steps or 0 for r in rs)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL_W_IN, 2.3), constrained_layout=True,
                                 gridspec_kw={"width_ratios": [2.2, 1]})
    nums, n_pts = {}, set()
    for vi, v in enumerate(("default", "shaped")):
        vr = sorted([r for r in rs if r.variant == v], key=lambda r: r.seed or 0)
        series, finals = [], []
        for r in vr:
            m = r.metrics()
            if m is None or "step" not in m.columns:
                continue
            y = m["max_x"].rolling(window, min_periods=window).mean()
            ok = y.notna()
            if ok.sum() > 2:
                series.append((m.loc[ok, "step"].to_numpy(float), y[ok].to_numpy(float)))
            e = r.eval_points()
            fin = None
            if e is not None and not e.empty:
                t = e.tail(final_points)
                n_pts.add(len(t))
                fin = float((t["max_x_mean"] * t["n"]).sum() / t["n"].sum())
                finals.append(fin)
            nums[f"{v}_s{r.seed}"] = {"run": r.folder, "final_eval_max_x_mean": rnd(fin),
                                      "train_last_window_max_x_mean": rnd(m["max_x"].tail(window).mean()),
                                      "train_flags": int(m["flag_get"].sum()) if "flag_get" in m else None}
        c = ENTITY_COLOR[v]
        n = len(vr)
        lab = f"{v} ({n} seed{'s' if n != 1 else ''})"
        if len(series) == 1:
            a1.plot(*series[0], color=c, lw=1.2, label=lab)
        elif series:
            g, mu, lo, hi = band_on_grid(series)
            a1.fill_between(g, lo, hi, color=c, alpha=0.18, lw=0)
            a1.plot(g, mu, color=c, lw=1.2, label=lab)
        if finals:
            a2.scatter(np.full(len(finals), vi) + np.linspace(-0.12, 0.12, len(finals)), finals, s=14,
                       color=c, edgecolor=SURFACE, lw=0.8, zorder=3)
            a2.plot([vi - 0.25, vi + 0.25], [np.mean(finals)] * 2, color=INK, lw=1.0)
            nums[f"{v}_final_eval_seed_mean"] = rnd(np.mean(finals))
    a1.set_xlabel("agent steps")
    a1.set_ylabel(f"training max x ({window}-ep. mean)")
    kfmt(a1)
    a1.legend(loc="lower right")
    a2.set_xticks([0, 1], ["default", "shaped"])
    a2.set_xlim(-0.5, 1.5)
    a2.set_ylabel("final eval mean max x")
    a2.grid(axis="x", visible=False)
    tag = f"pilot, {budget / 1e3:.0f}k steps" if pilot else f"{budget / 1e6:g}M steps"
    algo_txt = "/".join(a.upper() for a in algos)
    a1.set_title(f"{algo_txt}, {tag}", loc="left", fontsize=7, color=INK2)
    F.save(fig, "fig_shaping",
           f"Stage 3 ({algo_txt}, 1-1, {tag}): default vs shaped reward. Left: training max x "
           f"({window}-episode moving mean, seed mean and min-max band). Right: final evaluation "
           f"(last {'/'.join(map(str, sorted(n_pts))) or final_points} eval points) per seed, line = "
           "seed mean. Judged on x-progress, not "
           "on return (the two rewards pay different amounts).",
           rs, nums, notes=["pilot budget: not the stage-3 main comparison"] if pilot else [])


# ---- stage 4 -----------------------------------------------------------------------------------
# Bar groups of fig_generalization: (axis label, algo, policy_mode, label filter). Only FINAL
# checkpoints enter the figure (the protocol's headline rule); the supplementary "best-on-1-1"
# DDQN checkpoints stay in the stage-4 report.
GEN_GROUPS = [
    ("DDQN\nfinal", "ddqn", "greedy", "_final"),
    ("PPO det.\nfinal", "ppo", "deterministic", "_final"),
    ("PPO sampled\nfinal", "ppo", "sampled", "_final"),
    ("Random", "reference", "random", "reference/random"),
    ("Always-\nright", "reference", "always_right", "reference/always_right"),
]


def pick_generalization_run(runs: list[Run], min_steps: int) -> Run | None:
    """The stage-4 evaluation of the main checkpoints: finished, has eval_levels.csv and at least one
    checkpoint with train_step >= min_steps. Prefers a committed record over a raw copy, then the
    run with the most result rows, then the latest finish."""
    cands = [r for r in runs if r.kind == "generalization" and r.status == "finished"
             and (r.path / "eval_levels.csv").exists()
             and any((g.get("train_step") or 0) >= min_steps for g in r.summary.get("generalization", []))]
    if not cands:
        return None
    return max(cands, key=lambda r: (r.source == "record", len(r.summary.get("results", []) or []),
                                     str(r.summary.get("finished_at") or "")))


def fig_generalization(F: Figures, runs: list[Run], min_steps: int):
    r = pick_generalization_run(runs, min_steps)
    if r is None:
        return F.pending("fig_generalization",
                         f"no finished stage-4 evaluation of a main checkpoint (train_step >= {min_steps}) "
                         "with eval_levels.csv",
                         "experiments/stage-4-generalization/<record>/{eval_levels.csv,summary.json}")
    ev = read_csv(r.path / "eval_levels.csv")
    levels = ["1-1", "1-2"]
    # per checkpoint (label) x mode x level: mean max x over its episodes (= summary aggregate)
    per = ev.groupby(["label", "algo", "policy_mode", "level"])["max_x"].agg(["mean", "size"]).reset_index()
    agg_check = {(row["label"], row["policy_mode"], row["level"]): (row.get("aggregate") or {}).get("max_x_mean")
                 for row in r.summary.get("results", []) or []}
    fig, ax = plt.subplots(figsize=(COL_W_IN, 2.5), constrained_layout=True)
    nums, mismatches = {}, []
    width = 0.36
    for i, (lab, algo, mode, filt) in enumerate(GEN_GROUPS):
        sel = per[(per["algo"] == algo) & (per["policy_mode"] == mode)
                  & (per["label"].str.endswith(filt) if not filt.startswith("reference/")
                     else per["label"] == filt)]
        entry = {}
        for j, lvl in enumerate(levels):
            s = sel[sel["level"] == lvl].sort_values("label")
            vals = s["mean"].to_numpy(float)
            if not len(vals):
                continue
            for _, row in s.iterrows():
                ref = agg_check.get((row["label"], mode, lvl))
                if ref is not None and abs(ref - row["mean"]) > 0.01:
                    mismatches.append(f"{row['label']} {mode} {lvl}: csv {row['mean']:.2f} vs summary {ref}")
            mu = vals.mean()
            sd = vals.std(ddof=1) if len(vals) > 1 else None
            xpos = i + (j - 0.5) * width
            ax.bar(xpos, mu, width=width * 0.92, color=ENTITY_COLOR[lvl],
                   alpha=0.9 if algo != "reference" else 0.45, edgecolor="none",
                   label=(f"level {lvl}" + (" (training)" if lvl == "1-1" else " (unseen)")) if i == 0 else None,
                   zorder=2)
            if sd is not None:
                ax.errorbar(xpos, mu, yerr=sd, color=INK, lw=0.8, capsize=1.8, capthick=0.8, zorder=3)
            entry[lvl] = {"n": int(len(vals)), "episodes_each": int(s["size"].iloc[0]),
                          "mean": rnd(mu), "std_over_seeds": rnd(sd) if sd is not None else None,
                          "values": [rnd(v) for v in vals], "labels": list(s["label"])}
        if "1-1" in entry and "1-2" in entry:
            entry["ratio_of_means"] = rnd(entry["1-2"]["mean"] / entry["1-1"]["mean"], 3)
        nums[lab.replace("\n", " ")] = entry
    rr = nums.get("Random", {}).get("1-2")
    if rr:
        ax.axhline(rr["mean"], color=REF_COLOR, lw=0.8, ls="--", zorder=1)
        # right end: above the always-right bars, where no bar reaches the line
        ax.annotate(f"random on 1-2: {rr['mean']:.0f}", xy=(1.0, rr["mean"]),
                    xycoords=("axes fraction", "data"), xytext=(-2, 2), textcoords="offset points",
                    ha="right", va="bottom", fontsize=6, color=INK2, zorder=6)
    ax.axvline(2.5, color=GRID, lw=0.8, zorder=0)
    ax.set_xticks(range(len(GEN_GROUPS)), [g[0] for g in GEN_GROUPS])
    ax.set_ylabel("eval mean max x (30 episodes)")
    ax.set_ylim(0, 1200)
    ax.legend(loc="upper right", ncol=1, handlelength=1.0)
    ax.grid(axis="x", visible=False)
    n_seeds = {k: v.get("1-1", {}).get("n") for k, v in nums.items()}
    F.save(fig, "fig_generalization",
           "Stage 4, zero-shot transfer of the final stage-2 checkpoints (preliminary settings): "
           "evaluation mean max x on the training level 1-1 and the unseen level 1-2 (30 episodes per "
           "checkpoint, mode and level; eps 0.05, random start 0-30, eval seed 1000). Agent bars = mean "
           "over 3 seeds, error bars = sample std over seeds; reference bars = one 30-episode run. "
           "Dashed line: random play on 1-2.",
           [r], nums, notes=[f"seeds per group: {n_seeds}"] + (["MISMATCH " + m for m in mismatches]
                                                                if mismatches else
                                                                ["per-checkpoint means match summary.json aggregates"]))


# ---- main --------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, type=Path, help="output folder (figures + manifest)")
    ap.add_argument("--experiments", type=Path, default=DEFAULT_EXPERIMENTS)
    ap.add_argument("--runs-root", type=Path, default=None, help="raw run folders (read-only)")
    ap.add_argument("--window", type=int, default=100, help="episodes in the training moving mean")
    ap.add_argument("--final-points", type=int, default=3, help="eval points in the final window")
    ap.add_argument("--min-main-steps", type=int, default=500_000,
                    help="runs with fewer total steps are pilots and stay out of the main figures")
    ap.add_argument("--include-running", action="store_true",
                    help="also plot runs whose summary.json is not 'finished' (default: skip them)")
    args = ap.parse_args(argv)

    out = args.out.resolve()
    if args.runs_root and out.is_relative_to(args.runs_root.resolve()):
        print("--out must not be inside --runs-root (runs are read-only)", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)

    records = discover(args.experiments, "record")
    raw = discover(args.runs_root, "raw") if args.runs_root else []
    runs = merge_runs(records, raw)
    print(f"found {len(records)} record runs, {len(raw)} raw runs, {len(runs)} after de-duplication")

    F = Figures(out)
    skipped: list[dict] = []
    eps, base_used = load_baselines(runs)
    floor = floor_numbers(eps)
    fig_baselines(F, eps, base_used)
    fig_ddqn_pilot(F, runs, floor, args.window)
    mains = main_runs(runs, 2, args.min_main_steps, args.include_running, skipped)
    fig_learning_curves(F, mains, floor, args.window)
    fig_eval_curves(F, mains, floor, eval_reference(runs), args.final_points)
    fig_ppo_stability(F, mains)
    fig_shaping(F, runs, args.window, args.final_points, args.include_running)
    fig_generalization(F, runs, args.min_main_steps)

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "public/project/scripts/make_figures.py",
        "repo_head": git_head(REPO_ROOT),
        "note": "repo_head is the checked-out commit; uncommitted changes are not reflected in it",
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "style": {"dpi": DPI, "width_cm": 8.5, "font_pt": 7.5, "max_bytes": MAX_BYTES,
                  "palette": PALETTE, "entity_colors": ENTITY_COLOR},
        "floor": floor,
        "figures": F.items,
        "pending": [f["id"] for f in F.items if f["status"] == "pending"],
        "skipped_runs": skipped,
        "runs_seen": [{"folder": r.folder, "kind": r.kind, "stage": r.stage, "status": r.status,
                       "source": r.source, "path": rel(r.path)} for r in runs],
    }
    with open(out / "figures_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(f"manifest: {out / 'figures_manifest.json'}")
    bad = [f["id"] for f in F.items if f.get("status") == "made" and not f["size_ok"]]
    if bad:
        print(f"WARNING: over {MAX_BYTES // 1024} KB: {bad}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
