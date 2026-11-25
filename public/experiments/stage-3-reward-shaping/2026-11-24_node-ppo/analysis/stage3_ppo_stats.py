"""Stage 3, PPO arm on Alon's node (RX 7900 XTX): shaped vs default reward at reward scale 1/15.

    python public/experiments/stage-3-reward-shaping/2026-11-24_node-ppo/analysis/stage3_ppo_stats.py

numpy only. Paths are resolved from this file (repo root = 5 levels up). Read-only inputs:
  ../node/ppo_shaped_rs15_1-1_s{0,1,2}/{eval.csv,summary.json,progress.csv.gz}
      shaped arm, copied unchanged from the comms branch
      alon/compute/results/to-baruh/2026-11-24_stage3-shaped-ppo/
  alon/compute/results/to-baruh/2026-11-22_stage2-decisions/alt9_ppo_rs15_s{0,1,2}/
      default arm = the stage-2 PPO main runs (decision 9), committed on main
  ../stage4-shaped-ppo/eval_levels.csv
      stage 4 of the shaped finals (top action + eps and sampled, + random), copied unchanged from
      .../2026-11-24_stage3-shaped-ppo/stage4/s4_ppo_shaped_rs15_s012/
  public/experiments/stage-4-generalization/2026-11-22_node-stage4/node/{s4_ppo_rs15_s012,s4_ref_fixed_actions}/eval_levels.csv
      stage 4 of the default finals and the fixed "always right + jump" reference

Score of a run = mean max_x over the episodes of its last 3 eval points (3 x 10 = 30 episodes).
Group = mean, sample std (n-1), seed-bootstrap 95% CI. Bootstrap: B = 10,000, percentile, a fresh
np.random.default_rng(0) per interval; "unpaired" resamples both groups independently, "paired"
resamples the per-seed differences. With n = 3 there are only 10 distinct resampled means: crude.
"Plays always right + jump" = same max_x AND length as the reference episode with the same index
and level (same eval seed and start perturbation), as in node_stage4_stats.py.
Writes scores.csv, stage4.csv and stats.json next to this script.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REC = HERE.parent
REPO = HERE.parents[4]
DEF = REPO / "alon" / "compute" / "results" / "to-baruh" / "2026-11-22_stage2-decisions"
S4N = REPO / "public" / "experiments" / "stage-4-generalization" / "2026-11-22_node-stage4" / "node"
B = 10_000
LEVELS = ("1-1", "1-2")
ARMS = {
    "shaped": [REC / "node" / f"ppo_shaped_rs15_1-1_s{s}" for s in range(3)],
    "default": [DEF / f"alt9_ppo_rs15_s{s}" for s in range(3)],
}


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def read_rows(p: Path):
    op = gzip.open if p.suffix == ".gz" else open
    with op(p, "rt", encoding="utf-8", newline="") as f:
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


def run_stats(d: Path):
    ev = read_rows(d / "eval.csv")
    by = {}
    for r in ev:
        by.setdefault(int(r["train_step"]), []).append(r)
    by = dict(sorted(by.items()))
    last = list(by)[-3:]
    eps = [r for s in last for r in by[s]]
    mx = np.array([fnum(r["max_x"]) for r in eps])
    sm = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    tot, hk = sm["totals"], sm["hacking"]
    prog = read_rows(d / "progress.csv.gz")
    ent = -np.array([fnum(r.get("train/entropy_loss")) for r in prog])
    kl = np.array([fnum(r.get("train/approx_kl")) for r in prog])
    ok = ~np.isnan(ent)
    fe = sm["final_eval"]["aggregate"]["max_x_mean"]
    return {
        "run": d.name, "commit": sm["git"]["commit"], "device": sm["device"]["name"],
        "started_at": sm["started_at"], "eval_points": len(by), "final_steps": last,
        "score": float(mx.mean()), "median_max_x": float(np.median(mx)),
        "completions_of_30": int(sum(int(float(r["flag_get"])) for r in eps)),
        "share_x_gt_1000": round(float((mx > 1000).mean()), 3),
        "eval_flags_all_points": int(sum(int(float(r["flag_get"])) for r in ev)), "eval_episodes_all": len(ev),
        "curve": {s: float(np.mean([fnum(r["max_x"]) for r in rs])) for s, rs in by.items()},
        "summary_final_eval_max_x_mean": fe,
        "train_flag_gets": tot.get("flag_gets"), "first_train_flag_step": tot.get("first_train_flag_step"),
        "train_episodes": tot.get("episodes"), "wall_time_s": tot.get("wall_time_s"),
        "train_steps_per_s": tot.get("train_steps_per_s"),
        "ppo_updates_logged": int(ok.sum()), "ppo_min_entropy": round(float(np.nanmin(ent)), 4),
        "ppo_updates_entropy_lt_0.1": int((ent[ok] < 0.1).sum()), "ppo_max_approx_kl": round(float(np.nanmax(kl)), 4),
        "hack_run_flags": hk.get("run_flags"), "hack_episode_flag_counts": hk.get("episode_flag_counts"),
        "hack_return_rise": hk.get("return_rise"), "hack_max_x_change": hk.get("max_x_change"),
    }


def cell(rs, label, mode, level):
    out = [r for r in rs if r["label"] == label and r["policy_mode"] == mode and r["level"] == level]
    return sorted(out, key=lambda r: int(r["episode"]))


def main():
    out = {"score": "mean max_x over the episodes of the last 3 eval points (30 episodes per run)",
           "bootstrap": {"B": B, "rng": "fresh np.random.default_rng(0) per interval", "method": "percentile"}}
    runs = {arm: [run_stats(d) for d in dirs] for arm, dirs in ARMS.items()}
    with open(HERE / "scores.csv", "w", encoding="utf-8", newline="") as f:
        keys = [k for k in runs["shaped"][0] if k not in ("curve", "hack_episode_flag_counts", "final_steps")]
        w = csv.writer(f)
        w.writerow(["arm", "seed"] + keys + ["hack_episode_flag_counts"])
        for arm, rs in runs.items():
            for s, r in enumerate(rs):
                w.writerow([arm, s] + [round(r[k], 1) if k == "score" else
                                       (";".join(r[k]) or "none") if k == "hack_run_flags" else r[k] for k in keys]
                           + [json.dumps(r["hack_episode_flag_counts"], separators=(",", ":"))])
    sc = {arm: [r["score"] for r in rs] for arm, rs in runs.items()}
    out["groups"] = {arm: desc(v) for arm, v in sc.items()}
    out["shaped_minus_default"] = diff(sc["shaped"], sc["default"])
    pooled = np.array(sc["shaped"] + sc["default"])
    within = math.sqrt((np.var(sc["shaped"], ddof=1) + np.var(sc["default"], ddof=1)) / 2)
    out["noise"] = {"sd_6_runs_pooled": round(float(pooled.std(ddof=1)), 1), "sd_within_arms_pooled": round(within, 1),
                    "sd_of_difference_of_two_3run_means": round(within * math.sqrt(2 / 3), 1)}
    out["noise"]["observed_diff_in_sd"] = round(out["shaped_minus_default"]["mean"] / out["noise"]["sd_of_difference_of_two_3run_means"], 2)
    # curves: seed-mean per eval point
    steps = list(runs["shaped"][0]["curve"])
    steps_d = list(runs["default"][0]["curve"])
    assert steps == steps_d, "eval points differ between arms"
    cm = {arm: [float(np.mean([r["curve"][s] for r in rs])) for s in steps] for arm, rs in runs.items()}
    ahead = [s for s, a, b in zip(steps, cm["shaped"], cm["default"]) if a > b]
    out["curves"] = {"eval_steps": steps, "seed_mean": {k: [round(v, 1) for v in x] for k, x in cm.items()},
                     "points_shaped_ahead": len(ahead), "n_points": len(steps), "steps_shaped_ahead": ahead}
    out["runs"] = {arm: [{k: v for k, v in r.items() if k != "curve"} for r in rs] for arm, rs in runs.items()}
    out["checks"] = {"score_equals_summary_final_eval": all(abs(r["score"] - r["summary_final_eval_max_x_mean"]) < 0.051
                                                            for rs in runs.values() for r in rs)}

    # ---- stage 4 ------------------------------------------------------------------------------
    sh = read_rows(REC / "stage4-shaped-ppo" / "eval_levels.csv")
    df = read_rows(S4N / "s4_ppo_rs15_s012" / "eval_levels.csv")
    fx = read_rows(S4N / "s4_ref_fixed_actions" / "eval_levels.csv")
    arj = {lv: {r["episode"]: (r["max_x"], r["length"]) for r in cell(fx, "reference/always_right_jump", "always_right_jump", lv)}
           for lv in LEVELS}
    rand = {lv: float(np.mean([fnum(r["max_x"]) for r in cell(sh, "reference/random", "random", lv)])) for lv in LEVELS}
    key = lambda rs: [(r["episode"], r["max_x"], r["length"]) for r in rs]
    out["stage4_random"] = {lv: round(rand[lv], 1) for lv in LEVELS}
    out["stage4_random_identical_to_node_stage4_job"] = all(
        key(cell(sh, "reference/random", "random", lv)) == key(cell(df, "reference/random", "random", lv)) for lv in LEVELS)
    groups = {
        "shaped, top action + eps": (sh, [f"ppo_shaped_rs15_1-1_s{s}" for s in range(3)], "deterministic"),
        "default, top action + eps": (df, [f"alt9_ppo_rs15_s{s}" for s in range(3)], "deterministic"),
        "shaped, sampled": (sh, [f"ppo_shaped_rs15_1-1_s{s}" for s in range(3)], "sampled"),
        "default, sampled": (df, [f"alt9_ppo_rs15_s{s}" for s in range(3)], "sampled"),
    }
    s4rows, s4 = [], {}
    for g, (src, labels, mode) in groups.items():
        per = {lv: [] for lv in LEVELS}
        extra = {lv: {"flags": [], "arj": [], "x_lt_200": [], "cap_2000": []} for lv in LEVELS}
        for lab in labels:
            for lv in LEVELS:
                rs = cell(src, lab, mode, lv)
                assert len(rs) == 30, (g, lab, lv, len(rs))
                m = np.array([fnum(r["max_x"]) for r in rs])
                per[lv].append(float(m.mean()))
                e = extra[lv]
                e["flags"].append(sum(int(float(r["flag_get"])) for r in rs))
                e["arj"].append(sum(1 for r in rs if arj[lv].get(r["episode"]) == (r["max_x"], r["length"])))
                e["x_lt_200"].append(int((m < 200).sum()))
                e["cap_2000"].append(sum(1 for r in rs if int(r["length"]) >= 2000))
                s4rows.append({"group": g, "label": lab, "mode": mode, "level": lv, "mean_max_x": round(float(m.mean()), 1),
                               "median_max_x": float(np.median(m)), "flags_of_30": e["flags"][-1],
                               "episodes_equal_always_right_jump": e["arj"][-1], "episodes_x_lt_200": e["x_lt_200"][-1], "episodes_at_2000_cap": e["cap_2000"][-1]})
        s4[g] = {"1-1": desc(per["1-1"]), "1-2": desc(per["1-2"]),
                 "ratio_of_means": round(float(np.mean(per["1-2"]) / np.mean(per["1-1"])), 2),
                 "ratio_per_seed": [round(b / a, 2) for a, b in zip(per["1-1"], per["1-2"])],
                 "1-2_minus_random": round(float(np.mean(per["1-2"]) - rand["1-2"]), 1),
                 "share_x_lt_200_1-2": round(sum(extra["1-2"]["x_lt_200"]) / 90, 2), **{f"{k}_{lv}": extra[lv][k] for lv in LEVELS for k in extra[lv]}}
    out["stage4"] = s4
    out["stage4_differences"] = {
        f"shaped - default, {mode} | {lv}": diff(s4[f"shaped, {mode}"][lv]["per_seed"], s4[f"default, {mode}"][lv]["per_seed"])
        for mode in ("top action + eps", "sampled") for lv in LEVELS}
    with open(HERE / "stage4.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(s4rows[0]))
        w.writeheader()
        w.writerows(s4rows)
    (HERE / "stats.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    for arm, rs in runs.items():
        for r in rs:
            print(f"{arm:8s} {r['run']:24s} {r['commit']} score {r['score']:7.1f} (summary {r['summary_final_eval_max_x_mean']}) "
                  f"compl {r['completions_of_30']} evalflags {r['eval_flags_all_points']}/{r['eval_episodes_all']} "
                  f"trainflags {r['train_flag_gets']} entmin {r['ppo_min_entropy']} kl {r['ppo_max_approx_kl']} "
                  f"runflags {r['hack_run_flags']} sps {r['train_steps_per_s']} wall {r['wall_time_s']}")
    print(json.dumps({k: out[k] for k in ("groups", "shaped_minus_default", "noise", "checks")}, indent=1))
    print("curves ahead", out["curves"]["points_shaped_ahead"], "/", out["curves"]["n_points"], out["curves"]["steps_shaped_ahead"])
    print("random", out["stage4_random"], out["stage4_random_identical_to_node_stage4_job"])
    for g, s in s4.items():
        print(f"{g:28s} 1-1 {s['1-1']['mean']} {s['1-1']['per_seed']} sd {s['1-1']['std']} | 1-2 {s['1-2']['mean']} {s['1-2']['per_seed']} sd {s['1-2']['std']}"
              f" ratio {s['ratio_of_means']} 1-2-rand {s['1-2_minus_random']} arj12 {s['arj_1-2']} arj11 {s['arj_1-1']} flags {s['flags_1-1']} {s['flags_1-2']} x<200 {s['share_x_lt_200_1-2']} cap12 {s['cap_2000_1-2']}")
    for k, v in out["stage4_differences"].items():
        print(k, v)


if __name__ == "__main__":
    main()
