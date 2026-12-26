"""Stage 6 (novelty) on Alon's node (RX 7900 XTX): novelty A (DDQN "train for transfer") and novelty B
("why PPO collapses"), recomputed from the job logs and the stage-4 evaluation files.

    python public/experiments/stage-6-novelty/2026-11-26_node/analysis/stage6_stats.py

numpy + matplotlib. Paths are resolved from this file (repo root = 4 levels above this folder's parent).
Read-only inputs:
  ../logs/s6_<group>_s{0,1,2}.log
      training logs of the 21 stage-6 runs. The runs' eval.csv / summary.json / progress.csv.gz were
      git-ignored on the comms branch (runs/ folder) and are missing, so the 1-1 training-time score is
      parsed from the "[eval]" (PPO) / "eval @" (DDQN) lines: one line per eval point, 10 episodes,
      max_x mean printed with 1 decimal. Score = mean of the last 3 eval-point means = mean over the
      30 episodes (exact up to the print rounding, |error| <= 0.05).
  ../logs/ppo-lr*-b*_rs15_1-1_s10.log
      the 6 PPO tuning-screen runs (stage-3 decision 5, seed 10), same parsing.
  ../stage4/s6_eval_<group>/eval_levels.csv
      stage-4 evaluation of the final checkpoints (30 episodes per level, eval seed 1000, eps 0.05,
      mixed starts <= 30, PPO --ppo-mode both, random reference), copied unchanged.
  alon/compute/results/to-baruh/2026-11-21_stage2-ddqn-1M/stage2_ddqn_s{0,1,2}/eval.csv   DDQN baseline
  alon/compute/results/to-baruh/2026-11-21_stage2-ppo-1M/stage2_ppo_s{0,1,2}/eval.csv     PPO scale 1.0
  alon/compute/results/to-baruh/2026-11-22_stage2-decisions/alt9_ppo_rs15_s{0,1,2}/eval.csv  PPO 1/15 main
  public/experiments/stage-4-generalization/2026-11-22_node-stage4/node/
      {s4_ddqn_proposal_s012, s4_ppo_rs15_s012, s4_ref_fixed_actions}/eval_levels.csv
      stage 4 of the DDQN and PPO 1/15 baselines, and the fixed "always right + jump" reference.
  (stage 4 of the PPO scale-1.0 baseline is the new job ../stage4/s6_eval_stage2_ppo_baseline/)

Group = mean, sample std (n-1), seed-bootstrap 95% CI. Bootstrap: B = 10,000, percentile, a fresh
np.random.default_rng(0) per interval; "unpaired" resamples both groups independently, "paired"
resamples the per-seed differences (same seed index, same initial weights for the same algorithm).
With n = 3 there are only 10 distinct resampled means: the CIs are crude.
"Plays always right + jump" = same max_x AND length as the reference episode with the same index and
level (same eval seed and start perturbation), as in node_stage4_stats.py.
Writes scores.csv, stage4.csv, stats.json and fig_stage6.png next to this script.
"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REC = HERE.parent
REPO = HERE.parents[4]
ALON = REPO / "alon" / "compute" / "results" / "to-baruh"
S4N = REPO / "public" / "experiments" / "stage-4-generalization" / "2026-11-22_node-stage4" / "node"
LOGS = REC / "logs"
B = 10_000
LEVELS = ("1-1", "1-2")
FLAG_X = 3161
RANDOM_REF = {"1-1": 844.6, "1-2": 648.2}  # mixed-start eval references (stage 4), recomputed below

# group id -> (label, algo, kind, source)  kind: "log" = stage-6 run logs, "csv" = reused eval.csv
GROUPS = {
    "ddqn_base": ("DDQN baseline (stage2_ddqn)", "ddqn", "csv", [ALON / "2026-11-21_stage2-ddqn-1M" / f"stage2_ddqn_s{s}" for s in range(3)]),
    "ddqn_aug": ("DDQN + aug shift", "ddqn", "log", [LOGS / f"s6_ddqn_aug_s{s}.log" for s in range(3)]),
    "ddqn_starts": ("DDQN + random starts", "ddqn", "log", [LOGS / f"s6_ddqn_starts_s{s}.log" for s in range(3)]),
    "ddqn_sticky25": ("DDQN + sticky 0.25", "ddqn", "log", [LOGS / f"s6_ddqn_sticky25_s{s}.log" for s in range(3)]),
    "ddqn_all": ("DDQN + all three", "ddqn", "log", [LOGS / f"s6_ddqn_all_s{s}.log" for s in range(3)]),
    "ppo_rs1": ("PPO scale 1.0 (stage2_ppo)", "ppo", "csv", [ALON / "2026-11-21_stage2-ppo-1M" / f"stage2_ppo_s{s}" for s in range(3)]),
    "ppo_rs15": ("PPO scale 1/15, main (alt9_ppo_rs15)", "ppo", "csv", [ALON / "2026-11-22_stage2-decisions" / f"alt9_ppo_rs15_s{s}" for s in range(3)]),
    "ppo_nr": ("PPO 1.0 + normalize-reward", "ppo", "log", [LOGS / f"s6_ppo_nr_s{s}.log" for s in range(3)]),
    "ddqn_7act": ("DDQN 7 actions (alt3_ddqn_7act, stage-2 ablation; context only)", "ddqn", "csv", [ALON / "2026-11-22_stage2-decisions" / f"alt3_ddqn_7act_s{s}_r2" for s in range(3)]),
    "ppo_noadv": ("PPO 1.0 + no-normalize-advantage", "ppo", "log", [LOGS / f"s6_ppo_noadv_s{s}.log" for s in range(3)]),
    "ppo_rs15_noadv": ("PPO 1/15 + no-normalize-advantage", "ppo", "log", [LOGS / f"s6_ppo_rs15_noadv_s{s}.log" for s in range(3)]),
}
# group id -> (eval_levels.csv, [labels])
STAGE4 = {
    "ddqn_base": (S4N / "s4_ddqn_proposal_s012", [f"stage2_ddqn_s{s}" for s in range(3)]),
    "ddqn_aug": (REC / "stage4" / "s6_eval_ddqn_aug", [f"s6_ddqn_aug_s{s}" for s in range(3)]),
    "ddqn_starts": (REC / "stage4" / "s6_eval_ddqn_starts", [f"s6_ddqn_starts_s{s}" for s in range(3)]),
    "ddqn_sticky25": (REC / "stage4" / "s6_eval_ddqn_sticky25", [f"s6_ddqn_sticky25_s{s}" for s in range(3)]),
    "ddqn_all": (REC / "stage4" / "s6_eval_ddqn_all", [f"s6_ddqn_all_s{s}" for s in range(3)]),
    "ppo_rs1": (REC / "stage4" / "s6_eval_stage2_ppo_baseline", [f"stage2_ppo_s{s}" for s in range(3)]),
    "ppo_rs15": (S4N / "s4_ppo_rs15_s012", [f"alt9_ppo_rs15_s{s}" for s in range(3)]),
    "ppo_nr": (REC / "stage4" / "s6_eval_ppo_nr", [f"s6_ppo_nr_s{s}" for s in range(3)]),
    "ppo_noadv": (REC / "stage4" / "s6_eval_ppo_noadv", [f"s6_ppo_noadv_s{s}" for s in range(3)]),
    "ppo_rs15_noadv": (REC / "stage4" / "s6_eval_ppo_rs15_noadv", [f"s6_ppo_rs15_noadv_s{s}" for s in range(3)]),
}
SCREEN = [(lr, mb, LOGS / f"ppo-lr{lr}-b{mb}_rs15_1-1_s10.log") for lr in ("0.0001", "0.00025", "0.0005") for mb in (128, 256)]

# Alon's numbers (alon-results-message.md), for the cross-check
ALON_MSG = {
    "train_score_mean": {"ddqn_base": 1175.9, "ddqn_aug": 768.3, "ddqn_starts": 862.1, "ddqn_sticky25": 773.9, "ddqn_all": 774.0,
                         "ppo_rs1": 637.5, "ppo_rs15": 793.2, "ppo_nr": 1863.2, "ppo_noadv": 689.2, "ppo_rs15_noadv": 930.8},
    "train_score_std": {"ddqn_aug": 47.6, "ddqn_starts": 228.5, "ddqn_sticky25": 51.8, "ddqn_all": 58.1,
                        "ppo_nr": 293.3, "ppo_noadv": 161.8, "ppo_rs15_noadv": 82.3},
    "ppo_nr_per_seed": [1964, 2093, 1533],
    "train_flags": {"ppo_rs15": [3, 5, 4], "ppo_nr": [136, 165, 163], "ppo_noadv": [0, 0, 2], "ppo_rs15_noadv": [2, 8, 3]},
    "last3_eval_flags_ppo_nr": [8, 12, 3],
    "s4_ddqn": {"ddqn_base": (1122.1, 447.5, 0.40, -200.7), "ddqn_aug": (868.3, 364.3, 0.42, -283.9),
                "ddqn_starts": (835.1, 475.1, 0.57, -173.1), "ddqn_sticky25": (837.4, 428.8, 0.51, -219.4),
                "ddqn_all": (805.1, 584.0, 0.73, -64.2)},
    "s4_ppo": {"ppo_rs1": ((628.3, 700.1), (255.5, 458.3)), "ppo_rs15": ((753.8, 853.4), (390.4, 573.5)),
               "ppo_nr": ((1739.6, 1577.3), (367.6, 512.2)), "ppo_noadv": ((815.0, 799.6), (273.1, 425.2)),
               "ppo_rs15_noadv": ((874.5, 834.8), (410.3, 550.2))},
    "ppo_nr_s4_completion_pct": {"deterministic": 22, "sampled": 8},
    "ppo_nr_arj": {"1-2": [28, 18, 18], "1-1": [1, 0, 1]}, "ppo_rs15_arj_1-2": [29, 30, 27],
    "ddqn_all_1-2_sd": 183,
    "screen": {("0.0001", 128): 671.1, ("0.0001", 256): 570.4, ("0.00025", 128): 928.5, ("0.00025", 256): 664.0,
               ("0.0005", 128): 1266.7, ("0.0005", 256): 595.1},
    "screen_train_flags_best": 59,
}

RE_PPO_EVAL = re.compile(r"^\[eval\] step\s+(\d+) \| max_x mean\s+([\d.]+) median\s+([\d.]+) max\s+(\d+) \| completion ([\d.]+)")
RE_DQN_EVAL = re.compile(r"^eval @\s+(\d+) \| (\d+) ep \| max_x mean\s+([\d.]+) median\s+([\d.]+) max\s+(\d+) \| return\s+([-\d.]+) \| flags ([\d.]+)")
RE_PPO_STEP = re.compile(r"^step\s+(\d+) \|.*\| flags (\d+) \|")
RE_FINISHED = re.compile(r"finished \(total_steps\): (?:(\d+) steps, (\d+) episodes|(\d+) episodes, (\d+) steps).*?([\d.]+) s ->")
RE_GIT = re.compile(r"git=(\w+)")


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def read_rows(p: Path):
    with open(p, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def ci(vals):
    rng = np.random.default_rng(0)
    x = np.asarray(vals, float)
    m = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)
    return [round(float(np.percentile(m, 2.5)), 1), round(float(np.percentile(m, 97.5)), 1)]


def ci_unpaired(a, b):
    rng = np.random.default_rng(0)
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = a[rng.integers(0, len(a), size=(B, len(a)))].mean(1) - b[rng.integers(0, len(b), size=(B, len(b)))].mean(1)
    return [round(float(np.percentile(m, 2.5)), 1), round(float(np.percentile(m, 97.5)), 1)]


def desc(vals):
    x = np.asarray(vals, float)
    return {"per_seed": [round(float(v), 1) for v in x], "mean": round(float(x.mean()), 1),
            "std": round(float(x.std(ddof=1)), 1), "ci95": ci(x)}


def diff(a, b):
    d = [x - y for x, y in zip(a, b)]
    return {"mean": round(float(np.mean(a) - np.mean(b)), 1), "per_seed": [round(v, 1) for v in d],
            "ci95_paired_by_seed": ci(d), "ci95_unpaired": ci_unpaired(a, b),
            "seeds_ahead": int(sum(v > 0 for v in d))}


def parse_log(p: Path):
    """Eval points, training-flag counter and totals of one training log."""
    evals, flags_last, git, fin = {}, None, None, None
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        m = RE_PPO_EVAL.match(line)
        if m:
            evals[int(m[1])] = {"mean": float(m[2]), "median": float(m[3]), "max": int(m[4]),
                                "flags": round(float(m[5]) * 10)}
            continue
        m = RE_DQN_EVAL.match(line)
        if m:
            assert int(m[2]) == 10, line
            evals[int(m[1])] = {"mean": float(m[3]), "median": float(m[4]), "max": int(m[5]),
                                "flags": round(float(m[7]) * 10)}
            continue
        m = RE_PPO_STEP.match(line)
        if m:
            flags_last = (int(m[1]), int(m[2]))
        if git is None and (g := RE_GIT.search(line)):
            git = g[1]
        if "finished (total_steps)" in line:
            m = RE_FINISHED.search(line)
            fin = {"steps": int(m[1] or m[4]), "episodes": int(m[2] or m[3]), "wall_time_s": float(m[5])}
    return {"evals": dict(sorted(evals.items())), "train_flags_last_progress_line": flags_last, "git": git, "finished": fin}


def run_from_log(p: Path):
    lg = parse_log(p)
    steps = list(lg["evals"])
    last = steps[-3:]
    score = float(np.mean([lg["evals"][s]["mean"] for s in last]))
    return {"run": p.stem, "source": f"logs/{p.name}", "git": lg["git"], "eval_points": len(steps), "final_steps": last,
            "score": score, "last3_point_means": [lg["evals"][s]["mean"] for s in last],
            "last3_eval_flags": int(sum(lg["evals"][s]["flags"] for s in last)),
            "eval_flags_all_points": int(sum(e["flags"] for e in lg["evals"].values())),
            "eval_max_x_max": max(e["max"] for e in lg["evals"].values()),
            "curve": {s: e["mean"] for s, e in lg["evals"].items()},
            "train_flags_last_progress_line": lg["train_flags_last_progress_line"], **(lg["finished"] or {})}


def run_from_csv(d: Path):
    ev = read_rows(d / "eval.csv")
    by = {}
    for r in ev:
        by.setdefault(int(r["train_step"]), []).append(r)
    by = dict(sorted(by.items()))
    last = list(by)[-3:]
    eps = [r for s in last for r in by[s]]
    sm = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    return {"run": d.name, "source": str(d.relative_to(REPO)).replace("\\", "/") + "/eval.csv", "git": sm["git"]["commit"],
            "eval_points": len(by), "final_steps": last,
            "score": float(np.mean([fnum(r["max_x"]) for r in eps])),
            "last3_point_means": [round(float(np.mean([fnum(r["max_x"]) for r in by[s]])), 1) for s in last],
            "last3_eval_flags": int(sum(int(float(r["flag_get"])) for r in eps)),
            "eval_flags_all_points": int(sum(int(float(r["flag_get"])) for r in ev)),
            "eval_max_x_max": int(max(fnum(r["max_x"]) for r in ev)),
            "curve": {s: float(np.mean([fnum(r["max_x"]) for r in rs])) for s, rs in by.items()},
            "train_flags_summary": sm["totals"].get("flag_gets"), "wall_time_s": sm["totals"].get("wall_time_s")}


def cell(rs, label, mode, level):
    out = [r for r in rs if r["label"] == label and r["policy_mode"] == mode and r["level"] == level]
    return sorted(out, key=lambda r: int(r["episode"]))


def close(a, b, tol):
    return a is not None and b is not None and abs(a - b) <= tol


def make_figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7.5, "font.family": "sans-serif", "axes.spines.top": False,
                         "axes.spines.right": False})
    order = [("ddqn_base", "DDQN\nbaseline"), ("ddqn_aug", "+ aug\nshift"), ("ddqn_starts", "+ random\nstarts"),
             ("ddqn_sticky25", "+ sticky\n0.25"), ("ddqn_all", "+ all\nthree"),
             ("ppo_rs1", "PPO 1.0\n(stage 2)"), ("ppo_rs15", "PPO 1/15\n(main)"), ("ppo_nr", "PPO 1.0\n+ reward\nnorm."),
             ("ppo_noadv", "PPO 1.0\nno adv.\nnorm."), ("ppo_rs15_noadv", "PPO 1/15\nno adv.\nnorm.")]
    s4 = out["stage4"]
    key = lambda g: f"{g} | greedy" if g.startswith("ddqn") else f"{g} | top action + eps"
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    for lv, dx, col in (("1-1", -0.2, "#9bb7e0"), ("1-2", 0.2, "#2a62b8")):
        means = [s4[key(g)][lv]["mean"] for g, _ in order]
        ax.bar(x + dx, means, 0.38, color=col, label=f"{lv} ({'training level' if lv == '1-1' else 'unseen'})")
        for i, (g, _) in enumerate(order):
            ps = s4[key(g)][lv]["per_seed"]
            ax.scatter(np.full(len(ps), x[i] + dx) + np.array([-0.08, 0, 0.08]), ps, s=6, color="#1f1e1b", zorder=3, lw=0)
    for lv, ls in (("1-1", (0, (1, 2))), ("1-2", (0, (4, 3)))):
        ax.axhline(out["stage4_random"][lv], color="#52514e", lw=0.8, ls=ls, label=f"random play on {lv} ({out['stage4_random'][lv]})")
    ax.axvline(4.5, color="#c9c8c0", lw=0.6)
    ax.text(2.0, 2060, "Novelty A: DDQN (greedy + ε)", ha="center", va="top", fontsize=7)
    ax.text(7.0, 2060, "Novelty B: PPO (top action + ε)", ha="center", va="top", fontsize=7)
    ax.set_xticks(x, [l for _, l in order], fontsize=5.8)
    ax.set_ylabel("mean max x (30 episodes,\nfinal checkpoint)")
    ax.set_ylim(0, 2100)
    ax.grid(axis="y", color="#e1e0d9", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    fig.tight_layout()
    fig.savefig(HERE / "fig_stage6.png", dpi=300)


def main():
    out = {"score": "mean max_x over the episodes of the last 3 eval points (3 x 10 = 30 episodes per run), level 1-1",
           "score_source_stage6_runs": "log [eval] / 'eval @' lines (eval.csv missing; see README)",
           "bootstrap": {"B": B, "rng": "fresh np.random.default_rng(0) per interval", "method": "percentile"}}
    runs = {}
    for g, (label, algo, kind, src) in GROUPS.items():
        runs[g] = [run_from_log(p) if kind == "log" else run_from_csv(p) for p in src]
    sc = {g: [r["score"] for r in rs] for g, rs in runs.items()}
    out["groups"] = {g: {"label": GROUPS[g][0], **desc(v)} for g, v in sc.items()}

    # ---- 1-1 contrasts (training-time score) -------------------------------------------------
    out["contrasts_1-1"] = {
        "B1  ppo_nr - ppo_rs15 (main PPO)": diff(sc["ppo_nr"], sc["ppo_rs15"]),
        "B1' ppo_nr - ddqn_base (stage-2 DDQN)": diff(sc["ppo_nr"], sc["ddqn_base"]),
        "ctx ppo_nr - ddqn_7act (best DDQN of stage 2, 7 actions)": diff(sc["ppo_nr"], sc["ddqn_7act"]),
        "H5  ppo_nr - ppo_rs1 (pre-registered baseline)": diff(sc["ppo_nr"], sc["ppo_rs1"]),
        "H6  ppo_noadv - ppo_rs1": diff(sc["ppo_noadv"], sc["ppo_rs1"]),
        "H7  ppo_rs15_noadv - ppo_rs15": diff(sc["ppo_rs15_noadv"], sc["ppo_rs15"]),
        **{f"A   {g} - ddqn_base": diff(sc[g], sc["ddqn_base"]) for g in ("ddqn_aug", "ddqn_starts", "ddqn_sticky25", "ddqn_all")},
    }
    out["runs"] = {g: [{k: v for k, v in r.items() if k != "curve"} for r in rs] for g, rs in runs.items()}

    # ---- stage 4 ------------------------------------------------------------------------------
    fx = read_rows(S4N / "s4_ref_fixed_actions" / "eval_levels.csv")
    arj = {lv: {r["episode"]: (r["max_x"], r["length"]) for r in cell(fx, "reference/always_right_jump", "always_right_jump", lv)}
           for lv in LEVELS}
    ar = {lv: {r["episode"]: (r["max_x"], r["length"]) for r in cell(fx, "reference/always_right", "always_right", lv)}
          for lv in LEVELS}
    src_rows = {g: read_rows(d / "eval_levels.csv") for g, (d, _) in STAGE4.items()}
    rkey = lambda rs: [(r["episode"], r["max_x"], r["length"]) for r in rs]
    base_rand = {lv: rkey(cell(src_rows["ddqn_base"], "reference/random", "random", lv)) for lv in LEVELS}
    same = {lv: {k for k in arj[lv] if arj[lv][k] == ar[lv][k]} for lv in LEVELS}
    out["stage4_fixed_refs_identical_episodes"] = {lv: len(same[lv]) for lv in LEVELS}
    out["stage4_fixed_refs"] = {name: {lv: round(float(np.mean([int(v[0]) for v in d[lv].values()])), 1) for lv in LEVELS}
                                for name, d in (("always right + jump", arj), ("always right", ar))}
    out["stage4_random"] = {lv: round(float(np.mean([int(m) for _, m, _ in base_rand[lv]])), 1) for lv in LEVELS}
    out["checks"] = {"stage4_random_identical_in_all_jobs": {
        g: all(rkey(cell(rs, "reference/random", "random", lv)) == base_rand[lv] for lv in LEVELS) for g, rs in src_rows.items()}}
    s4, s4rows = {}, []
    s4_raw = {}  # unrounded per-seed means: the stage-4 contrasts bootstrap these, not the printed values
    for g, (d, labels) in STAGE4.items():
        modes = [("greedy", "greedy")] if g.startswith("ddqn") else [("deterministic", "top action + eps"), ("sampled", "sampled")]
        for mode, mname in modes:
            per = {lv: [] for lv in LEVELS}
            extra = {lv: {"flags": [], "arj": [], "ar": [], "arj_only": [], "ar_only": [], "x_lt_200": [], "cap_2000": []} for lv in LEVELS}
            for lab in labels:
                for lv in LEVELS:
                    rs = cell(src_rows[g], lab, mode, lv)
                    assert len(rs) == 30, (g, lab, mode, lv, len(rs))
                    m = np.array([fnum(r["max_x"]) for r in rs])
                    per[lv].append(float(m.mean()))
                    e = extra[lv]
                    e["flags"].append(sum(int(float(r["flag_get"])) for r in rs))
                    e["arj"].append(sum(1 for r in rs if arj[lv].get(r["episode"]) == (r["max_x"], r["length"])))
                    e["ar"].append(sum(1 for r in rs if ar[lv].get(r["episode"]) == (r["max_x"], r["length"])))
                    # only the episodes where the two fixed references differ tell them apart
                    e["arj_only"].append(sum(1 for r in rs if r["episode"] not in same[lv] and arj[lv].get(r["episode"]) == (r["max_x"], r["length"])))
                    e["ar_only"].append(sum(1 for r in rs if r["episode"] not in same[lv] and ar[lv].get(r["episode"]) == (r["max_x"], r["length"])))
                    e["x_lt_200"].append(int((m < 200).sum()))
                    e["cap_2000"].append(sum(1 for r in rs if int(r["length"]) >= 2000))
                    s4rows.append({"group": g, "label": lab, "mode": mname, "level": lv, "mean_max_x": round(float(m.mean()), 1),
                                   "median_max_x": float(np.median(m)), "flags_of_30": e["flags"][-1],
                                   "episodes_equal_always_right_jump": e["arj"][-1],
                                   "episodes_equal_always_right": e["ar"][-1],
                                   "distinguishing_episodes_equal_right_jump": e["arj_only"][-1],
                                   "distinguishing_episodes_equal_right": e["ar_only"][-1], "episodes_x_lt_200": e["x_lt_200"][-1],
                                   "episodes_at_2000_cap": e["cap_2000"][-1]})
            s4_raw[f"{g} | {mname}"] = per
            s4[f"{g} | {mname}"] = {
                "1-1": desc(per["1-1"]), "1-2": desc(per["1-2"]),
                "ratio_of_means": round(float(np.mean(per["1-2"]) / np.mean(per["1-1"])), 2),
                "ratio_per_seed": [round(b / a, 2) for a, b in zip(per["1-1"], per["1-2"])],
                "1-2_minus_random": round(float(np.mean(per["1-2"]) - out["stage4_random"]["1-2"]), 1),
                "1-2_minus_random_ci95": [round(v - out["stage4_random"]["1-2"], 1) for v in ci(per["1-2"])],
                "share_x_lt_200_1-2": round(sum(extra["1-2"]["x_lt_200"]) / 90, 2),
                **{f"{k}_{lv}": extra[lv][k] for lv in LEVELS for k in extra[lv]}}
    out["stage4"] = s4
    ps = lambda k, lv: s4_raw[k][lv]
    out["contrasts_stage4"] = {
        "A4  ddqn_all - ddqn_base | 1-2": diff(ps("ddqn_all | greedy", "1-2"), ps("ddqn_base | greedy", "1-2")),
        **{f"A   {g} - ddqn_base | {lv}": diff(ps(f"{g} | greedy", lv), ps("ddqn_base | greedy", lv))
           for g in ("ddqn_aug", "ddqn_starts", "ddqn_sticky25", "ddqn_all") for lv in LEVELS},
        **{f"B   ppo_nr - ppo_rs15 | {m} | {lv}": diff(ps(f"ppo_nr | {m}", lv), ps(f"ppo_rs15 | {m}", lv))
           for m in ("top action + eps", "sampled") for lv in LEVELS},
        **{f"B   ppo_nr - ppo_rs1 | {m} | {lv}": diff(ps(f"ppo_nr | {m}", lv), ps(f"ppo_rs1 | {m}", lv))
           for m in ("top action + eps", "sampled") for lv in LEVELS},
        "B1' ppo_nr top action - ddqn_base | 1-1": diff(ps("ppo_nr | top action + eps", "1-1"), ps("ddqn_base | greedy", "1-1")),
        "B1' ppo_nr top action - ddqn_base | 1-2": diff(ps("ppo_nr | top action + eps", "1-2"), ps("ddqn_base | greedy", "1-2")),
    }
    with open(HERE / "stage4.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(s4rows[0]))
        w.writeheader()
        w.writerows(s4rows)

    # ---- PPO tuning screen (seed 10) --------------------------------------------------------
    screen = []
    for lr, mb, p in SCREEN:
        r = run_from_log(p)
        screen.append({"lr": lr, "minibatch": mb, "run": r["run"], "git": r["git"], "score": round(r["score"], 1),
                       "last3_eval_flags": r["last3_eval_flags"], "eval_flags_all_points": r["eval_flags_all_points"],
                       "train_flags_last_progress_line": r["train_flags_last_progress_line"],
                       "wall_time_s": r.get("wall_time_s"), "episodes": r.get("episodes")})
    out["ppo_screen_seed10"] = screen

    # ---- scores.csv -------------------------------------------------------------------------
    with open(HERE / "scores.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "seed", "run", "source", "git", "eval_points", "final_steps", "score_last3_mean_max_x",
                    "last3_point_means", "last3_eval_flags", "eval_flags_all_points", "eval_max_x_max",
                    "train_flags", "train_flags_note", "wall_time_s"])
        for g, rs in runs.items():
            for s, r in enumerate(rs):
                if "train_flags_summary" in r:
                    tf, note = r["train_flags_summary"], "summary.json totals.flag_gets"
                elif r["train_flags_last_progress_line"]:
                    st, n = r["train_flags_last_progress_line"]
                    tf, note = n, f">= this; counter on the last progress line (step {st})"
                else:
                    tf, note = "", "not in DDQN log"
                w.writerow([g, s, r["run"], r["source"], r["git"], r["eval_points"], " ".join(map(str, r["final_steps"])),
                            round(r["score"], 1), " ".join(map(str, r["last3_point_means"])), r["last3_eval_flags"],
                            r["eval_flags_all_points"], r["eval_max_x_max"], tf, note, r.get("wall_time_s", "")])

    # ---- cross-check against Alon's message -------------------------------------------------
    A, mm = ALON_MSG, []

    def chk(what, mine, his, tol):
        ok = close(mine, his, tol)
        if not ok:
            mm.append({"what": what, "recomputed": mine, "alon": his})
        return ok

    for g, v in A["train_score_mean"].items():
        chk(f"1-1 final mean {g}", out["groups"][g]["mean"], v, 0.15)
    for g, v in A["train_score_std"].items():
        chk(f"1-1 final std {g}", out["groups"][g]["std"], v, 0.15)
    for s, v in enumerate(A["ppo_nr_per_seed"]):
        chk(f"ppo_nr 1-1 final s{s}", round(sc["ppo_nr"][s]), v, 0.5)
    for s, v in enumerate(A["last3_eval_flags_ppo_nr"]):
        chk(f"ppo_nr last-3 eval flags s{s}", runs["ppo_nr"][s]["last3_eval_flags"], v, 0)
    for g, vals in A["train_flags"].items():
        for s, v in enumerate(vals):
            r = runs[g][s]
            if "train_flags_summary" in r:
                chk(f"training flags {g} s{s}", r["train_flags_summary"], v, 0)
            elif r["train_flags_last_progress_line"][1] > v:
                mm.append({"what": f"training flags {g} s{s}", "recomputed_lower_bound": r["train_flags_last_progress_line"], "alon": v})
    for g, (v11, v12, ratio, d) in A["s4_ddqn"].items():
        k = f"{g} | greedy"
        chk(f"stage4 1-1 {g}", s4[k]["1-1"]["mean"], v11, 0.15)
        chk(f"stage4 1-2 {g}", s4[k]["1-2"]["mean"], v12, 0.15)
        chk(f"stage4 ratio {g}", s4[k]["ratio_of_means"], ratio, 0.005)
        chk(f"stage4 1-2 minus random {g}", s4[k]["1-2_minus_random"], d, 0.15)
    for g, ((t11, s11), (t12, s12)) in A["s4_ppo"].items():
        chk(f"stage4 1-1 top {g}", s4[f"{g} | top action + eps"]["1-1"]["mean"], t11, 0.15)
        chk(f"stage4 1-1 sampled {g}", s4[f"{g} | sampled"]["1-1"]["mean"], s11, 0.15)
        chk(f"stage4 1-2 top {g}", s4[f"{g} | top action + eps"]["1-2"]["mean"], t12, 0.15)
        chk(f"stage4 1-2 sampled {g}", s4[f"{g} | sampled"]["1-2"]["mean"], s12, 0.15)
    for m, pct in A["ppo_nr_s4_completion_pct"].items():
        k = "ppo_nr | " + ("top action + eps" if m == "deterministic" else "sampled")
        chk(f"ppo_nr stage4 1-1 completion % {m}", round(100 * sum(s4[k]["flags_1-1"]) / 90), pct, 0.5)
    for lv, vals in A["ppo_nr_arj"].items():
        if s4["ppo_nr | top action + eps"][f"arj_{lv}"] != vals:
            mm.append({"what": f"ppo_nr arj {lv}", "recomputed": s4["ppo_nr | top action + eps"][f"arj_{lv}"], "alon": vals})
    if s4["ppo_rs15 | top action + eps"]["arj_1-2"] != A["ppo_rs15_arj_1-2"]:
        mm.append({"what": "ppo_rs15 arj 1-2", "recomputed": s4["ppo_rs15 | top action + eps"]["arj_1-2"], "alon": A["ppo_rs15_arj_1-2"]})
    chk("ddqn_all 1-2 per-seed SD", round(s4["ddqn_all | greedy"]["1-2"]["std"]), A["ddqn_all_1-2_sd"], 0.5)
    for row in screen:
        chk(f"screen lr {row['lr']} mb {row['minibatch']}", row["score"], A["screen"][(row["lr"], row["minibatch"])], 0.15)
    best = next(r for r in screen if r["lr"] == "0.0005" and r["minibatch"] == 128)
    if best["train_flags_last_progress_line"][1] > A["screen_train_flags_best"]:
        mm.append({"what": "screen best training flags", "recomputed_lower_bound": best["train_flags_last_progress_line"], "alon": 59})
    out["alon_crosscheck"] = {"mismatches": mm, "n_mismatches": len(mm),
                              "not_verifiable": ["low-entropy update counts (progress.csv.gz missing; logs carry no entropy)",
                                                 "exact training-flag totals of the stage-6 PPO runs (summary.json missing; "
                                                 "the log counter stops at the last progress line, step 993,280)"]}
    out["checks"]["baseline_scores_match_stage2_record"] = {
        "ddqn_base": out["groups"]["ddqn_base"]["per_seed"] == [1191.8, 1077.2, 1258.7],
        "ppo_rs15": out["groups"]["ppo_rs15"]["per_seed"] == [636.3, 1028.7, 714.6],
        "ppo_rs1": out["groups"]["ppo_rs1"]["per_seed"] == [800.6, 589.6, 522.3]}
    out["checks"]["eval_points"] = {g: [r["eval_points"] for r in rs] for g, rs in runs.items()}
    out["checks"]["flag_max_x"] = {g: [r["eval_max_x_max"] for r in rs] for g, rs in runs.items() if g.startswith("ppo")}

    (HERE / "stats.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    make_figure(out)

    # ---- console ---------------------------------------------------------------------------
    for g, rs in runs.items():
        for r in rs:
            print(f"{g:15s} {r['run']:24s} {r['git']:>10s} pts {r['eval_points']} score {r['score']:7.1f} last3 {r['last3_point_means']} "
                  f"fl3 {r['last3_eval_flags']} flall {r['eval_flags_all_points']} xmax {r['eval_max_x_max']} "
                  f"tf {r.get('train_flags_summary', r.get('train_flags_last_progress_line'))} wall {r.get('wall_time_s')}")
    for g, v in out["groups"].items():
        print(f"{g:15s} {v['per_seed']} {v['mean']} ± {v['std']} {v['ci95']}")
    for k, v in out["contrasts_1-1"].items():
        print("1-1", k, v)
    print("random", out["stage4_random"], out["checks"]["stage4_random_identical_in_all_jobs"])
    for g, s in s4.items():
        print(f"{g:34s} 1-1 {s['1-1']['mean']} {s['1-1']['per_seed']} ±{s['1-1']['std']} | 1-2 {s['1-2']['mean']} {s['1-2']['per_seed']} ±{s['1-2']['std']}"
              f" ratio {s['ratio_of_means']} 1-2-rand {s['1-2_minus_random']} {s['1-2_minus_random_ci95']} arj12 {s['arj_1-2']} arj11 {s['arj_1-1']} ar12 {s['ar_1-2']} only(arj/ar) {s['arj_only_1-2']}/{s['ar_only_1-2']} 11: {s['arj_only_1-1']}/{s['ar_only_1-1']}"
              f" flags {s['flags_1-1']} {s['flags_1-2']} x<200 {s['share_x_lt_200_1-2']} cap12 {s['cap_2000_1-2']}")
    for k, v in out["contrasts_stage4"].items():
        print("s4", k, v)
    for r in screen:
        print("screen", r)
    print("checks", json.dumps(out["checks"]))
    print("MISMATCHES", json.dumps(mm, indent=1))


if __name__ == "__main__":
    main()
