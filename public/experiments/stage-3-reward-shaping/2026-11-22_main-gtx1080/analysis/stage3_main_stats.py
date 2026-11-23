"""Stage-3 main comparison on the GTX 1080: DDQN shaped vs DDQN default reward (numpy + matplotlib).

    python public/experiments/stage-3-reward-shaping/2026-11-22_main-gtx1080/analysis/stage3_main_stats.py \
        --runs "A:/courses/reinforcement learning/project/runs" \
        --node <folder holding Alon's to-baruh results of the comms branch> \
        --copy-to "A:/courses/reinforcement learning/project/runs/stage-3-reward-shaping/main-gtx1080-analysis"

Inputs (read only):
  <runs>/stage-3-reward-shaping/main-gtx1080/ddqn_shaped_1-1_s{0,1,2}/    shaped arm (eval.csv, metrics.csv, summary.json)
  <runs>/stage-2-dqn-vs-ppo/main-gtx1080/ddqn_default_1-1_s{0,1,2}/       default arm (same machine, same flags)
  <runs>/stage-4-generalization/stage3-shaped-gtx1080/eval_levels.csv      stage-4 re-evaluation of the shaped checkpoints
  <repo>/public/experiments/stage-4-generalization/2026-11-21_main-prelim/eval_levels.csv   default DDQN, same protocol
  <repo>/alon/compute/results/to-baruh/2026-11-21_stage2-ddqn-1M/stage2_ddqn_s{0,1,2}/  node DDQN proposal (main)
  <node>/2026-11-23_deterministic-1M/det1m_ddqn_s{0,1,2}_{a,b}/            node DDQN proposal reruns (comms branch)
  <node>/2026-11-23_miopen-fast-fix/fast1m_ddqn_s{0,1,2}_a/                node DDQN proposal, MIOpen fix (a == b)
  The 13th distinct node run, p5full_ddqn_s1_fc (PR #5 check), has no eval.csv in the repo; its score
  917.4 is cited from alon/compute/results/to-baruh/2026-11-22_pr5-pr7-checks/p5_compare_full.txt.

Score of a run = mean max_x over the episodes of its LAST 3 eval points (3 x 10 = 30 episodes), as in
stage-2 node_stats.py. Bootstrap: B = 10,000, percentile 95% interval, a fresh np.random.default_rng(0)
per interval. Group CI: seeds resampled with replacement. Difference: (a) PAIRED by seed (resample the
3 per-seed differences), (b) unpaired (both groups resampled independently, as node_stats.py).
With n = 3 there are only 10 distinct resampled means: the CIs are crude.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import shutil
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
B = 10_000
FINAL_POINTS = 3
FLAG_X = 3161
RANDOM_12 = None  # read from the files (reference/random on 1-2)


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def read_rows(path: Path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def points(rows):
    by = {}
    for r in rows:
        by.setdefault(int(r["train_step"]), []).append(r)
    return dict(sorted(by.items()))


def final_window(rows):
    by = points(rows)
    steps = list(by)[-FINAL_POINTS:]
    eps = [r for s in steps for r in by[s]]
    mx = np.array([fnum(r["max_x"]) for r in eps])
    dret = np.array([fnum(r.get("default_return") or r["return"]) for r in eps])
    curve = {s: float(np.mean([fnum(r["max_x"]) for r in rs])) for s, rs in by.items()}
    comp = {s: float(np.mean([int(float(r["flag_get"])) for r in rs])) for s, rs in by.items()}
    return {
        "eval_points": len(by), "final_steps": steps, "final_episodes": len(eps),
        "score": float(mx.mean()), "median": float(np.median(mx)),
        "completions": int(sum(int(float(r["flag_get"])) for r in eps)),
        "share_x_gt_1000": float((mx > 1000).mean()), "share_x_gt_2000": float((mx > 2000).mean()),
        "default_return_mean": float(dret.mean()),
        "distinct": len({(r["return"], r["length"], r["max_x"]) for r in eps}),
        "first_point_ge_1000": next((s for s, v in curve.items() if v >= 1000), None),
        "eval_flags_all_points": int(sum(int(float(r["flag_get"])) for r in rows)),
        "best_point": max(curve, key=lambda k: (curve[k], -k)),
        "curve": curve, "comp_curve": comp,
    }


def interval_group(x):
    rng = np.random.default_rng(0)
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)
    return [round(float(np.percentile(m, 2.5)), 1), round(float(np.percentile(m, 97.5)), 1)]


def interval_unpaired(a, b):
    rng = np.random.default_rng(0)
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = a[rng.integers(0, len(a), size=(B, len(a)))].mean(1) - b[rng.integers(0, len(b), size=(B, len(b)))].mean(1)
    return [round(float(np.percentile(m, 2.5)), 1), round(float(np.percentile(m, 97.5)), 1)]


def interval_paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    return interval_group(d)


def desc(vals):
    x = np.asarray(vals, float)
    return {"values": [round(float(v), 1) for v in x], "mean": round(float(x.mean()), 1),
            "std": round(float(x.std(ddof=1)), 1) if len(x) > 1 else None, "ci95": interval_group(x),
            "min": round(float(x.min()), 1), "max": round(float(x.max()), 1)}


def train_stats(run_dir: Path):
    p = run_dir / "metrics.csv"
    if not p.exists():
        p = run_dir / "metrics.csv.gz"
    rows = read_rows(p)
    flags = [r for r in rows if int(float(r["flag_get"])) == 1]
    comps = ["shaped_progress", "shaped_completion", "shaped_death", "shaped_stall", "shaped_time"]
    out = {"episodes": len(rows), "flag_episodes": len(flags),
           "flag_steps": [int(float(r["steps"])) for r in flags],
           "last100_max_x": round(float(np.mean([fnum(r["max_x"]) for r in rows[-100:]])), 1),
           "last100_default_return": round(float(np.mean([fnum(r["default_return"]) for r in rows[-100:]])), 1)
           if "default_return" in rows[0] else None,
           "hack_flag_counts_metrics_csv": {}}
    for r in rows:
        for f in filter(None, (r.get("hack_flags") or "").split(";")):
            out["hack_flag_counts_metrics_csv"][f] = out["hack_flag_counts_metrics_csv"].get(f, 0) + 1
    if rows[0].get("shaped_return") not in (None, ""):
        out["reward_components"] = {}
        for win, rs in (("all", rows), ("first100", rows[:100]), ("last100", rows[-100:])):
            d = {c: round(float(np.mean([fnum(r[c]) for r in rs])), 2) for c in comps}
            d["shaped_return"] = round(float(np.mean([fnum(r["shaped_return"]) for r in rs])), 2)
            d["default_return"] = round(float(np.mean([fnum(r["default_return"]) for r in rs])), 2)
            d["sum_of_terms_minus_shaped_return_max_abs"] = round(float(max(
                abs(sum(fnum(r[c]) for c in comps) - fnum(r["shaped_return"])) for r in rs)), 4)
            out["reward_components"][win] = d
        # shaped progress vs x progress (oscillation check): progress ~ final x - start x <= max_x - 40
        out["episodes_shaped_progress_gt_max_x_minus_40_plus_5"] = int(sum(
            1 for r in rows if fnum(r["shaped_progress"]) > fnum(r["max_x"]) - 40 + 5))
    # training curve, 100-episode rolling mean of max_x vs global steps
    st = np.cumsum([fnum(r["length"]) for r in rows]) if "steps" not in rows[0] else np.array([fnum(r["steps"]) for r in rows])
    mx = np.array([fnum(r["max_x"]) for r in rows])
    c = np.convolve(mx, np.ones(100) / 100, mode="valid")
    return out, (st[99:], c)


def gen_table(eval_levels: Path):
    rows = read_rows(eval_levels)
    t = {}
    for r in rows:
        k = (r["label"], r["policy_mode"], r["level"])
        t.setdefault(k, []).append(r)
    out = {}
    for (lab, mode, lev), rs in t.items():
        mx = np.array([fnum(r["max_x"]) for r in rs])
        out.setdefault(lab, {})[lev] = {"mode": mode, "n": len(rs), "max_x_mean": round(float(mx.mean()), 1),
                                         "median": float(np.median(mx)),
                                         "flags": int(sum(int(float(r["flag_get"])) for r in rs)),
                                         "max_steps_endings": sum(1 for r in rs if r["end_reason"] == "max_steps"),
                                         "train_step": rs[0]["train_step"], "_mx": mx}
    return out, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=r"A:\courses\reinforcement learning\project\runs")
    ap.add_argument("--node", required=True, help="folder with Alon's comms-branch to-baruh results")
    ap.add_argument("--copy-to", default=None)
    a = ap.parse_args()
    runs, node = Path(a.runs), Path(a.node)
    arms = {"shaped": [runs / "stage-3-reward-shaping" / "main-gtx1080" / f"ddqn_shaped_1-1_s{s}" for s in range(3)],
            "default": [runs / "stage-2-dqn-vs-ppo" / "main-gtx1080" / f"ddqn_default_1-1_s{s}" for s in range(3)]}
    out = {"score": "mean max_x over the episodes of the last 3 eval points (30 episodes per run)",
           "bootstrap": {"B": B, "rng": "fresh np.random.default_rng(0) per interval", "method": "percentile"},
           "runs": {}, "groups": {}}
    run_rows, fws, tcurves, scores = [], {}, {}, {}
    for arm, dirs in arms.items():
        for s, d in enumerate(dirs):
            ev = read_rows(d / "eval.csv")
            fw = final_window(ev)
            sm = json.loads((d / "summary.json").read_text(encoding="utf-8"))
            tot = sm["totals"]
            ts, tc = train_stats(d)
            tcurves.setdefault(arm, []).append(tc)
            fws.setdefault(arm, []).append(fw)
            scores.setdefault(arm, []).append(fw["score"])
            hk = sm.get("hacking") or {}
            sfe = (sm.get("eval") or {}).get("final") or {}
            row = {"arm": arm, "run": d.name, "seed": s, "commit": sm["git"]["commit"][:7],
                   "device": sm["device"]["name"], "started_at": sm["started_at"], "finished_at": sm["finished_at"],
                   "score_last3_mean_max_x": round(fw["score"], 1), "median_max_x": fw["median"],
                   "completions_of_30": fw["completions"], "share_x_gt_1000": round(fw["share_x_gt_1000"], 3),
                   "share_x_gt_2000": round(fw["share_x_gt_2000"], 3),
                   "default_return_last3": round(fw["default_return_mean"], 1), "distinct_of_30": fw["distinct"],
                   "eval_points": fw["eval_points"], "first_eval_point_mean_ge_1000": fw["first_point_ge_1000"],
                   "best_eval_point": fw["best_point"], "best_eval_point_mean": round(fw["curve"][fw["best_point"]], 1),
                   "eval_flags_all_points_of_210": fw["eval_flags_all_points"],
                   "train_flag_gets": tot["flag_gets"], "train_flag_episodes_metrics": ts["flag_episodes"],
                   "first_train_flag_step": tot["first_flag_step"], "train_episodes": tot["episodes"],
                   "train_last100_max_x": ts["last100_max_x"], "train_last100_default_return": ts["last100_default_return"],
                   "wall_time_s": tot["wall_time_s"], "steps_per_s": tot["steps_per_s"],
                   "train_steps_per_s": tot["train_steps_per_s"], "eval_wall_time_s": tot.get("eval_wall_time_s"),
                   "snapshot_wall_time_s": (sm.get("snapshots") or {}).get("wall_time_s"),
                   "resumes": len((sm.get("snapshots") or {}).get("resumes") or []),
                   "hack_run_flags": " ".join(hk.get("run_flags") or []) or "none",
                   **{f"hack_{k}": v for k, v in (hk.get("episode_flag_counts") or {}).items()},
                   "hack_return_rise": hk.get("return_rise"), "hack_max_x_change": hk.get("max_x_change")}
            run_rows.append(row)
            out["runs"][d.name] = {**row, "train": ts, "summary_eval_final": sfe,
                                   "summary_first_step_ge_1000": (sm.get("eval") or {}).get("first_step_max_x_mean_ge_1000"),
                                   "eval_hack_flag_counts": _evflags(ev)}
    for arm in arms:
        out["groups"][arm] = {**desc(scores[arm]),
                              "completions_last3_of_90": sum(f["completions"] for f in fws[arm]),
                              "eval_flags_all_points_of_630": sum(f["eval_flags_all_points"] for f in fws[arm]),
                              "train_flag_gets": [r["train_flag_gets"] for r in run_rows if r["arm"] == arm]}
    sh, de = scores["shaped"], scores["default"]
    out["shaped_minus_default"] = {
        "diff_of_means": round(float(np.mean(sh) - np.mean(de)), 1),
        "per_seed_paired": [round(x - y, 1) for x, y in zip(sh, de)],
        "ci95_paired_by_seed": interval_paired(sh, de),
        "ci95_unpaired": interval_unpaired(sh, de),
        "all_shaped_above_all_default": bool(min(sh) > max(de)),
        "seeds_shaped_ahead": int(sum(x > y for x, y in zip(sh, de))),
    }
    # curves
    steps = sorted(set(fws["shaped"][0]["curve"]) & set(fws["default"][0]["curve"]))
    cur = {}
    for arm in arms:
        cur[arm] = np.array([[f["curve"][s] for s in steps] for f in fws[arm]])
    ahead = cur["shaped"].mean(0) > cur["default"].mean(0)
    out["curves"] = {"steps": steps, "points_shaped_ahead": int(ahead.sum()), "n_points": len(steps),
                     "points_shaped_ahead_after_100k": int(ahead[[i for i, s in enumerate(steps) if s > 100_000]].sum()),
                     "n_points_after_100k": sum(1 for s in steps if s > 100_000),
                     "first_step_seed_mean_ge_1000": {arm: next((s for s, v in zip(steps, cur[arm].mean(0)) if v >= 1000), None) for arm in arms},
                     "first_step_ge_1000_per_seed": {arm: [f["first_point_ge_1000"] for f in fws[arm]] for arm in arms},
                     "auc_seed_mean_trapz_per_step": {arm: round(float(np.trapezoid(cur[arm].mean(0), steps) / (steps[-1] - steps[0])), 1) for arm in arms}}
    with open(HERE / "curves.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["train_step"] + [f"{arm}_{k}" for arm in arms for k in ("s0", "s1", "s2", "mean", "min", "max")] + ["shaped_ahead"])
        for i, s in enumerate(steps):
            w.writerow([s] + [x for arm in arms for x in [round(v, 1) for v in cur[arm][:, i]] +
                              [round(float(cur[arm][:, i].mean()), 1), round(float(cur[arm][:, i].min()), 1), round(float(cur[arm][:, i].max()), 1)]]
                       + [int(ahead[i])])

    # node DDQN proposal runs (second comparison, cross-machine)
    alon_main = REPO / "alon" / "compute" / "results" / "to-baruh" / "2026-11-21_stage2-ddqn-1M"
    node_runs = [("stage2_ddqn_s%d" % s, alon_main / f"stage2_ddqn_s{s}") for s in range(3)]
    node_runs += [(f"det1m_ddqn_s{s}_{x}", node / "2026-11-23_deterministic-1M" / f"det1m_ddqn_s{s}_{x}") for s in range(3) for x in "ab"]
    node_runs += [(f"fast1m_ddqn_s{s}_a", node / "2026-11-23_miopen-fast-fix" / f"fast1m_ddqn_s{s}_a") for s in range(3)]
    nd = {}
    for name, d in node_runs:
        sm = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        cfg = sm.get("config", {}).get("run", {})
        nd[name] = {"score": round(final_window(read_rows(d / "eval.csv"))["score"], 1),
                    "commit": sm["git"]["commit"], "device": sm["device"]["name"],
                    "fast_layers": cfg.get("fast_layers"), "reward": cfg.get("reward", "default"),
                    "deterministic": cfg.get("deterministic")}
    # fast1m b == a (Alon: bit-identical); verify on eval.csv
    fast_ab = {}
    for s in range(3):
        ea = (node / "2026-11-23_miopen-fast-fix" / f"fast1m_ddqn_s{s}_a" / "eval.csv").read_bytes()
        eb = (node / "2026-11-23_miopen-fast-fix" / f"fast1m_ddqn_s{s}_b" / "eval.csv").read_bytes()
        fast_ab[s] = ea == eb
    vals12 = [v["score"] for v in nd.values()]
    vals13 = vals12 + [917.4]
    out["node_ddqn_proposal"] = {
        "runs": nd, "fast1m_b_eval_csv_identical_to_a": fast_ab,
        "cited_without_file": {"p5full_ddqn_s1_fc": 917.4, "source": "alon/compute/results/to-baruh/2026-11-22_pr5-pr7-checks/p5_compare_full.txt"},
        "not_distinct": "p5full_ddqn_s2_fc_tt1 (1324.4) is bit-identical to det1m_ddqn_s2_b (Alon, det1m message); fast1m *_b identical to *_a",
        "distinct_12_from_files": desc(vals12),
        "distinct_13": {**desc(vals13), "ci95": None},
        "alon_reported_13": "1,014 +- 197 (694-1,324)",
        "main_3": desc([nd[f"stage2_ddqn_s{s}"]["score"] for s in range(3)]),
    }
    node3 = [nd[f"stage2_ddqn_s{s}"]["score"] for s in range(3)]
    out["shaped_gtx_minus_node_main"] = {"diff_of_means": round(float(np.mean(sh) - np.mean(node3)), 1),
                                         "ci95_unpaired": interval_unpaired(sh, node3),
                                         "per_seed": [round(x - y, 1) for x, y in zip(sh, node3)]}
    sd13 = float(np.std(vals13, ddof=1))
    out["noise_yardstick"] = {
        "single_run_sd_node13": round(sd13, 1),
        "sd_of_3_seed_mean": round(sd13 / math.sqrt(3), 1),
        "sd_of_difference_of_two_3_seed_means": round(sd13 * math.sqrt(2 / 3), 1),
        "sd_of_paired_mean_diff_if_independent": round(sd13 * math.sqrt(2) / math.sqrt(3), 1),
        "observed_diff_in_units_of_that_sd": round(out["shaped_minus_default"]["diff_of_means"] / (sd13 * math.sqrt(2 / 3)), 2),
        "gtx_default_3_within_node13_range": [min(vals13) <= v <= max(vals13) for v in de],
        "gtx_shaped_3_within_node13_range": [min(vals13) <= v <= max(vals13) for v in sh],
        "gtx_pooled_6_sd": round(float(np.std(sh + de, ddof=1)), 1),
    }

    # stage-4 generalization
    gen_dir = runs / "stage-4-generalization" / "stage3-shaped-gtx1080"
    gs, srows = gen_table(gen_dir / "eval_levels.csv")
    gd, drows = gen_table(REPO / "public" / "experiments" / "stage-4-generalization" / "2026-11-21_main-prelim" / "eval_levels.csv")
    rnd = gs["reference/random"]
    rnd_d = gd["reference/random"]
    gen = {"random_this_run": {l: rnd[l]["max_x_mean"] for l in rnd}, "random_prelim": {l: rnd_d[l]["max_x_mean"] for l in rnd_d},
           "random_episodes_identical": _same_eps(srows, drows, "reference/random"), "checkpoints": {}}
    for lab, lv in list(gs.items()) + [(k, v) for k, v in gd.items() if k.startswith("ddqn_")]:
        if lab.startswith("reference"):
            continue
        r1, r2 = lv["1-1"], lv["1-2"]
        gen["checkpoints"][lab] = {"arm": "shaped" if "shaped" in lab else "default", "train_step": r1["train_step"],
                                   "1-1": r1["max_x_mean"], "1-2": r2["max_x_mean"], "1-2_median": r2["median"],
                                   "gap": round(r1["max_x_mean"] - r2["max_x_mean"], 1),
                                   "ratio": round(r2["max_x_mean"] / r1["max_x_mean"], 3),
                                   "1-2_minus_random": round(r2["max_x_mean"] - rnd["1-2"]["max_x_mean"], 1),
                                   "flags_1-1": r1["flags"], "flags_1-2": r2["flags"],
                                   "max_steps_endings_1-2": r2["max_steps_endings"]}
    def grp(pred):
        ks = [k for k in gen["checkpoints"] if pred(k)]
        g = {"labels": ks}
        for lev in ("1-1", "1-2"):
            g[lev] = desc([gen["checkpoints"][k][lev] for k in ks])
        g["ratio_mean"] = round(float(np.mean([gen["checkpoints"][k]["ratio"] for k in ks])), 3)
        return g
    gen["groups"] = {"shaped_final": grp(lambda k: "shaped" in k and k.endswith("_final")),
                     "default_final": grp(lambda k: "shaped" not in k and k.endswith("_final")),
                     "shaped_best_on_1-1": grp(lambda k: "shaped" in k and "best" in k),
                     "default_best_on_1-1": grp(lambda k: "shaped" not in k and "best" in k)}
    fs = [gen["checkpoints"][f"ddqn_shaped_1-1_s{s}_final"]["1-2"] for s in range(3)]
    fd = [gen["checkpoints"][f"ddqn_s{s}_final"]["1-2"] for s in range(3)]
    gen["final_1-2_shaped_minus_default"] = {"diff_of_means": round(float(np.mean(fs) - np.mean(fd)), 1),
                                             "per_seed_paired": [round(x - y, 1) for x, y in zip(fs, fd)],
                                             "ci95_paired_by_seed": interval_paired(fs, fd)}
    # per-episode pooled 1-2 for final checkpoints vs random (episode-paired, same eval seed)
    rnd12 = rnd["1-2"]["_mx"]
    gen["final_1-2_vs_random_episode_paired"] = {}
    for arm, labs in (("shaped", [f"ddqn_shaped_1-1_s{s}_final" for s in range(3)]),
                      ("default", [f"ddqn_s{s}_final" for s in range(3)])):
        src = gs if arm == "shaped" else gd
        diffs = np.concatenate([src[l]["1-2"]["_mx"] - rnd12 for l in labs])
        gen["final_1-2_vs_random_episode_paired"][arm] = {"mean_diff": round(float(diffs.mean()), 1),
                                                          "episodes_above_random": int((diffs > 0).sum()), "n": len(diffs)}
    # 1-1 reproduction check: re-eval episodes 0-9 of the final vs training-time eval at 1M
    gen["reproduce_1-1_episodes_0_9"] = {}
    for s in range(3):
        lab = f"ddqn_shaped_1-1_s{s}_final"
        re = [r for r in srows if r["label"] == lab and r["level"] == "1-1"][:10]
        tr = points(read_rows(arms["shaped"][s] / "eval.csv"))[1_000_000]
        gen["reproduce_1-1_episodes_0_9"][lab] = all(a_["max_x"] == b_["max_x"] and a_["length"] == b_["length"] for a_, b_ in zip(re, tr))
    out["generalization"] = gen
    gsum = json.loads((gen_dir / "summary.json").read_text(encoding="utf-8")) if (gen_dir / "summary.json").exists() else {}
    out["generalization_run"] = {k: gsum.get(k) for k in ("started_at", "finished_at", "git", "device", "args") if k in gsum}

    cols = list(dict.fromkeys(k for r in run_rows for k in r))
    with open(HERE / "scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(run_rows)
    with open(HERE / "generalization.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["label", "arm", "train_step", "1-1", "1-2", "1-2_median", "gap", "ratio", "1-2_minus_random", "flags_1-1", "flags_1-2", "max_steps_endings_1-2"])
        for lab, v in gen["checkpoints"].items():
            w.writerow([lab, v["arm"], v["train_step"], v["1-1"], v["1-2"], v["1-2_median"], v["gap"], v["ratio"], v["1-2_minus_random"], v["flags_1-1"], v["flags_1-2"], v["max_steps_endings_1-2"]])
    (HERE / "stats.json").write_text(json.dumps(out, indent=1, default=_js), encoding="utf-8")
    make_figure(steps, cur, tcurves)
    print(json.dumps({k: out[k] for k in ("groups", "shaped_minus_default", "curves", "noise_yardstick", "shaped_gtx_minus_node_main")}, indent=1, default=_js))
    print(json.dumps(out["node_ddqn_proposal"], indent=1, default=_js))
    print(json.dumps({k: v for k, v in gen.items()}, indent=1, default=_js))
    for r in run_rows:
        print(r)
    if a.copy_to:
        dst = Path(a.copy_to)
        dst.mkdir(parents=True, exist_ok=True)
        for p in ("scores.csv", "curves.csv", "generalization.csv", "stats.json", "fig_stage3_gtx.png", Path(__file__).name):
            shutil.copy2(HERE / p, dst / p)


def _evflags(rows):
    c = {}
    for r in rows:
        for f in filter(None, (r.get("hack_flags") or "").split(";")):
            c[f] = c.get(f, 0) + 1
    return c


def _same_eps(a, b, lab):
    ra = [(r["level"], r["episode"], r["max_x"], r["length"]) for r in a if r["label"] == lab]
    rb = [(r["level"], r["episode"], r["max_x"], r["length"]) for r in b if r["label"] == lab]
    return ra == rb


def _js(o):
    if isinstance(o, np.ndarray):
        return None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def make_figure(steps, cur, tcurves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7.5, "font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8.5 / 2.54 * 1.25, 2.6), constrained_layout=True)
    style = {"default": ("#2a78d6", "DDQN, default reward"), "shaped": ("#eb6834", "DDQN, shaped reward")}
    for arm, (c, lab) in style.items():
        y = cur[arm]
        ax.fill_between(steps, y.min(0), y.max(0), color=c, alpha=0.18, lw=0)
        ax.plot(steps, y.mean(0), color=c, lw=1.4, label=lab + " (seed mean; band min-max of 3)")
    ax.axhline(844.6, color="#52514e", lw=0.8, ls=(0, (4, 3)))
    ax.text(20_000, 870, "random play, same eval seed and starts, 30 episodes (844.6)", fontsize=6, color="#52514e")
    ax.axvspan(875_000, 1_000_000, color="#e1e0d9", alpha=0.5, lw=0, zorder=0)
    ax.text(880_000, 1950, "final\nwindow", fontsize=6, color="#52514e", va="top")
    ax.set_xlim(0, 1_000_000)
    ax.set_ylim(0, 2000)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: "0" if v == 0 else f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k"))
    ax.grid(axis="y", color="#e1e0d9", lw=0.6)
    ax.set_xlabel("agent steps")
    ax.set_ylabel("eval mean max x (10 episodes)")
    ax.set_title("Stage 3, GTX 1080: evaluation on 1-1, 3 seeds per arm", fontsize=7.5)
    ax.legend(loc="upper left", fontsize=6.3, frameon=False)
    fig.savefig(HERE / "fig_stage3_gtx.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
