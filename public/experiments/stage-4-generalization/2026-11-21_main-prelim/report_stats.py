"""Seed-level statistics for the 2026-11-21 preliminary stage-2 / stage-4 reports (numpy only).

Inputs (read only):
  training/comparison.csv   analyze_runs.py output over the 6 stage-2 main runs (last-3-eval-points numbers)
  eval/summary.json         eval_generalization.py output (final + best-on-1-1 checkpoints, 1-1 and 1-2, 30 eps)
Output: stats/seed_stats.json (+ printed tables).

Bootstrap over seeds: resample the n=3 seed values with replacement (B = 20000, rng seed 0), percentile
95% CI of the mean; for a difference, resample each group independently. With n = 3 only 10 distinct
resampled means exist per group, so these CIs are crude and must be read as such.
"""
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
B = 20000
RNG = np.random.default_rng(0)


def boot_mean(x):
    x = np.asarray(x, float)
    idx = RNG.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(axis=1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def boot_diff(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ma = a[RNG.integers(0, len(a), size=(B, len(a)))].mean(axis=1)
    mb = b[RNG.integers(0, len(b), size=(B, len(b)))].mean(axis=1)
    d = ma - mb
    return [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]


def desc(x):
    x = np.asarray(x, float)
    return {
        "values": [round(float(v), 4) for v in x],
        "mean": round(float(x.mean()), 4),
        "std": round(float(x.std(ddof=1)), 4) if len(x) > 1 else None,
        "boot95_mean": boot_mean(x),
    }


def main():
    out = {"bootstrap": {"B": B, "rng_seed": 0, "method": "percentile, resample seeds with replacement"}}

    # ---- stage 2: last-3-eval-points (protocol decision 5) from analyze_runs ----
    rows = list(csv.DictReader(open(os.path.join(HERE, "training", "comparison.csv"), encoding="utf-8")))
    metrics = ["completion_rate", "max_x_mean", "max_x_median", "share_x_gt_1000", "default_return_mean",
               "final_distinct", "train_best_max_x", "train_last_max_x_mean", "train_flag_gets",
               "train_steps_per_s", "wall_time_s"]
    groups = {}
    for r in rows:
        algo = "ddqn" if r["run"].startswith("ddqn") else "ppo"
        groups.setdefault(algo, []).append(r)
    s2 = {}
    for algo, rs in groups.items():
        rs = sorted(rs, key=lambda r: int(r["seed"]))
        s2[algo] = {"runs": [r["run"] for r in rs]}
        for m in metrics:
            s2[algo][m] = desc([float(r[m]) for r in rs])
    s2["diff_ddqn_minus_ppo"] = {
        m: {"diff_of_means": round(s2["ddqn"][m]["mean"] - s2["ppo"][m]["mean"], 4),
            "boot95": boot_diff(s2["ddqn"][m]["values"], s2["ppo"][m]["values"])}
        for m in ["completion_rate", "max_x_mean", "max_x_median", "share_x_gt_1000", "default_return_mean"]
    }
    out["stage2_last3_points"] = s2

    # ---- final-checkpoint evaluation, 30 episodes per level (eval_generalization) ----
    ev = json.load(open(os.path.join(HERE, "eval", "summary.json"), encoding="utf-8"))
    res = {}
    for r in ev["results"]:
        res[(r["label"], r["policy_mode"], r["level"])] = r["aggregate"]
    ref = {}
    for (label, mode, level), a in res.items():
        if label.startswith("reference"):
            ref[f"{label}|{level}"] = {k: a[k] for k in ("max_x_mean", "max_x_median", "completion_rate",
                                                         "default_return_mean", "share_x_gt_1000",
                                                         "distinct_episodes")}
    out["references"] = ref
    rnd = {lvl: res[[k for k in res if k[0].startswith("reference") and "random" in k[0] and k[2] == lvl][0]]["max_x_mean"]
           for lvl in ("1-1", "1-2")}

    def cell(label, mode, level):
        return res[(label, mode, level)]

    combos = {
        "ddqn_final_greedy": ([f"ddqn_s{s}_final" for s in range(3)], "greedy"),
        "ppo_final_deterministic": ([f"ppo_s{s}_final" for s in range(3)], "deterministic"),
        "ppo_final_sampled": ([f"ppo_s{s}_final" for s in range(3)], "sampled"),
    }
    best = sorted({k[0] for k in res if "best-on-1-1" in k[0]})
    if best:
        combos["ddqn_best-on-1-1_greedy"] = (best, "greedy")
    fe = {}
    for name, (labels, mode) in combos.items():
        d = {"labels": labels, "mode": mode}
        for lvl in ("1-1", "1-2"):
            for m in ("max_x_mean", "max_x_median", "completion_rate", "default_return_mean", "share_x_gt_1000"):
                d[f"{lvl}:{m}"] = desc([cell(l, mode, lvl)[m] for l in labels])
        a = np.array([cell(l, mode, "1-1")["max_x_mean"] for l in labels])
        b = np.array([cell(l, mode, "1-2")["max_x_mean"] for l in labels])
        d["gap"] = desc(a - b)
        d["ratio"] = desc(b / a)
        d["above_random_1-2"] = desc(b - rnd["1-2"])
        d["above_random_1-1"] = desc(a - rnd["1-1"])
        fe[name] = d
    for lvl in ("1-1", "1-2"):
        for mode in ("deterministic", "sampled"):
            fe[f"diff_ddqn_final_minus_ppo_{mode}:{lvl}:max_x_mean"] = {
                "diff_of_means": round(fe["ddqn_final_greedy"][f"{lvl}:max_x_mean"]["mean"]
                                       - fe[f"ppo_final_{mode}"][f"{lvl}:max_x_mean"]["mean"], 4),
                "boot95": boot_diff(fe["ddqn_final_greedy"][f"{lvl}:max_x_mean"]["values"],
                                    fe[f"ppo_final_{mode}"][f"{lvl}:max_x_mean"]["values"]),
            }
        sd = [cell(f"ppo_s{s}_final", "sampled", lvl)["max_x_mean"] - cell(f"ppo_s{s}_final", "deterministic", lvl)["max_x_mean"]
              for s in range(3)]
        fe[f"ppo_sampled_minus_deterministic:{lvl}:max_x_mean"] = desc(sd)
    fe["random_reference_max_x_mean"] = rnd
    out["final_checkpoint_eval"] = fe

    os.makedirs(os.path.join(HERE, "stats"), exist_ok=True)
    with open(os.path.join(HERE, "stats", "seed_stats.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
