"""Stage 4 on Alon's node (RX 7900 XTX): zero-shot 1-1 -> 1-2 table, recomputed from the eval_levels.csv files.

    python public/experiments/stage-4-generalization/2026-11-22_node-stage4/analysis/node_stage4_stats.py

Inputs (read only, all in this record):
  ../node/s4_ddqn_proposal_s012/eval_levels.csv   DDQN proposal finals stage2_ddqn_s0-2 (+ random, 2 actions)
  ../node/s4_ppo_rs15_s012/eval_levels.csv        PPO reward 1/15 finals alt9_ppo_rs15_s0-2, top action and sampled (+ random)
  ../node/s4_ddqn_7act_s012/eval_levels.csv       DDQN 7 actions alt3_ddqn_7act_s0-2_r2 (+ random over 7 actions)
  ../node/s4_ref_fixed_actions/eval_levels.csv    always right, always right + jump
  (copied unchanged from the comms branch, alon/compute/results/to-baruh/2026-11-22_stage4-node/)
  GTX 1080 rows for comparison:
  public/experiments/stage-4-generalization/2026-11-21_main-prelim/eval_levels.csv            default DDQN finals
  public/experiments/stage-3-reward-shaping/2026-11-22_main-gtx1080/stage4-shaped/eval_levels.csv   shaped DDQN finals

Per checkpoint and level: mean max_x over 30 episodes. Group = mean +- sample std over 3 seeds.
"Plays always right + jump" = the episode has the same max_x AND length as the always-right-jump
reference episode with the same index and level (same eval seed, same start perturbation).
Bootstrap (paired DDQN node - GTX, seeds) B = 10,000, fresh np.random.default_rng(0), percentile.
Writes: node_stage4.csv, node_stage4_stats.json, fig_stage4_all.png next to this script.
Between-group differences: unpaired bootstrap (seeds resampled per group, as stage-2 node_stats.py) and
paired by seed index; same B and rng rule.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REC = HERE.parent
REPO = HERE.parents[4]
B = 10_000
LEVELS = ("1-1", "1-2")


def rows(path: Path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def cell(rs, label, mode, level):
    out = [r for r in rs if r["label"] == label and r["policy_mode"] == mode and r["level"] == level]
    out.sort(key=lambda r: int(r["episode"]))
    return out


def mx(rs):
    return np.array([float(r["max_x"]) for r in rs])


def summ(vals):
    v = np.array(vals, float)
    return {"mean": round(float(v.mean()), 1), "std": round(float(v.std(ddof=1)), 1) if len(v) > 1 else None,
            "per_seed": [round(float(x), 1) for x in v]}


def boot_paired(diff):
    rng = np.random.default_rng(0)
    d = np.asarray(diff, float)
    m = d[rng.integers(0, len(d), size=(B, len(d)))].mean(axis=1)
    return [round(float(np.percentile(m, 2.5)), 1), round(float(np.percentile(m, 97.5)), 1)]


def boot_unpaired(a, b):
    rng = np.random.default_rng(0)
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = a[rng.integers(0, len(a), size=(B, len(a)))].mean(1) - b[rng.integers(0, len(b), size=(B, len(b)))].mean(1)
    return [round(float(np.percentile(m, 2.5)), 1), round(float(np.percentile(m, 97.5)), 1)]


def make_figure(stats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7.5, "font.family": "sans-serif", "axes.spines.top": False,
                         "axes.spines.right": False})
    order = [("DDQN proposal (node)", "DDQN\n(node)"), ("DDQN default (GTX 1080)", "DDQN\n(GTX)"),
             ("DDQN shaped (GTX 1080)", "DDQN shaped\n(GTX)"), ("PPO 1/15, top action + eps (node)", "PPO 1/15\ntop action"),
             ("PPO 1/15, sampled (node)", "PPO 1/15\nsampled"), ("DDQN 7 actions (node)", "DDQN\n7 actions")]
    refs = [("random (2 actions)", "random"), ("always right + jump", "right+jump\n(fixed)")]
    labels = [l for _, l in order] + [l for _, l in refs]
    v11 = [stats["groups"][g]["1-1"]["mean"] for g, _ in order] + [stats["references"][r]["1-1"] for r, _ in refs]
    v12 = [stats["groups"][g]["1-2"]["mean"] for g, _ in order] + [stats["references"][r]["1-2"] for r, _ in refs]
    e11 = [stats["groups"][g]["1-1"]["std"] for g, _ in order] + [np.nan, np.nan]
    e12 = [stats["groups"][g]["1-2"]["std"] for g, _ in order] + [np.nan, np.nan]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    ax.bar(x - 0.2, v11, 0.38, yerr=e11, color="#9bb7e0", label="1-1 (training level)", error_kw={"lw": 0.7, "capsize": 2})
    ax.bar(x + 0.2, v12, 0.38, yerr=e12, color="#2a62b8", label="1-2 (unseen)", error_kw={"lw": 0.7, "capsize": 2})
    ax.axhline(stats["references"]["random (2 actions)"]["1-2"], color="#52514e", lw=0.8, ls=(0, (4, 3)))
    ax.text(len(labels) - 0.5, stats["references"]["random (2 actions)"]["1-2"] + 25, "random play on 1-2 (648.2)",
            fontsize=6, color="#52514e", ha="right")
    ax.axvline(len(order) - 0.5, color="#c9c8c0", lw=0.6)
    ax.set_xticks(x, labels, fontsize=6.3)
    ax.set_ylabel("mean max x (30 episodes)")
    ax.set_ylim(0, 1800)
    ax.grid(axis="y", color="#e1e0d9", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(HERE / "fig_stage4_all.png", dpi=300)


def main():
    node = REC / "node"
    ddqn = rows(node / "s4_ddqn_proposal_s012" / "eval_levels.csv")
    ppo = rows(node / "s4_ppo_rs15_s012" / "eval_levels.csv")
    act7 = rows(node / "s4_ddqn_7act_s012" / "eval_levels.csv")
    fixed = rows(node / "s4_ref_fixed_actions" / "eval_levels.csv")
    gtx_def = rows(REPO / "public/experiments/stage-4-generalization/2026-11-21_main-prelim/eval_levels.csv")
    gtx_sh = rows(REPO / "public/experiments/stage-3-reward-shaping/2026-11-22_main-gtx1080/stage4-shaped/eval_levels.csv")

    refs = {
        "random (2 actions)": [(ddqn, "reference/random", "random"), (ppo, "reference/random", "random")],
        "random (7 actions)": [(act7, "reference/random", "random")],
        "always right": [(fixed, "reference/always_right", "always_right")],
        "always right + jump": [(fixed, "reference/always_right_jump", "always_right_jump")],
    }
    ref_val = {}
    for name, srcs in refs.items():
        vals = {lv: [float(mx(cell(src, lab, mode, lv)).mean()) for src, lab, mode in srcs] for lv in LEVELS}
        ref_val[name] = {lv: round(vals[lv][0], 1) for lv in LEVELS}
        ref_val[name]["identical_across_jobs"] = all(len(set(round(x, 6) for x in vals[lv])) == 1 for lv in LEVELS)
    # random over 2 actions: the two node jobs and the GTX record must give the same episodes
    def ep_key(rs):
        return [(r["episode"], r["max_x"], r["length"]) for r in rs]
    rand_same = {lv: ep_key(cell(ddqn, "reference/random", "random", lv)) == ep_key(cell(ppo, "reference/random", "random", lv))
                 == ep_key(cell(gtx_def, "reference/random", "random", lv)) for lv in LEVELS}

    arj = {lv: cell(fixed, "reference/always_right_jump", "always_right_jump", lv) for lv in LEVELS}

    def matches_arj(rs, lv):
        ref = {r["episode"]: (r["max_x"], r["length"]) for r in arj[lv]}
        return sum(1 for r in rs if ref.get(r["episode"]) == (r["max_x"], r["length"]))

    groups = {
        "DDQN proposal (node)": (ddqn, [f"stage2_ddqn_s{s}" for s in range(3)], "greedy", "random (2 actions)"),
        "PPO 1/15, top action + eps (node)": (ppo, [f"alt9_ppo_rs15_s{s}" for s in range(3)], "deterministic", "random (2 actions)"),
        "PPO 1/15, sampled (node)": (ppo, [f"alt9_ppo_rs15_s{s}" for s in range(3)], "sampled", "random (2 actions)"),
        "DDQN 7 actions (node)": (act7, [f"alt3_ddqn_7act_s{s}_r2" for s in range(3)], "greedy", "random (7 actions)"),
        "DDQN default (GTX 1080)": (gtx_def, [f"ddqn_s{s}_final" for s in range(3)], "greedy", "random (2 actions)"),
        "DDQN shaped (GTX 1080)": (gtx_sh, [f"ddqn_shaped_1-1_s{s}_final" for s in range(3)], "greedy", "random (2 actions)"),
    }
    out_rows, stats = [], {"groups": {}, "references": ref_val, "random_2act_episode_identical_node_jobs_and_gtx": rand_same}
    for g, (src, labels, mode, ref) in groups.items():
        per = {lv: [] for lv in LEVELS}
        flags = {lv: [] for lv in LEVELS}
        arjm = {lv: [] for lv in LEVELS}
        cap = {lv: [] for lv in LEVELS}
        x200 = {lv: [] for lv in LEVELS}
        for lab in labels:
            for lv in LEVELS:
                rs = cell(src, lab, mode, lv)
                assert len(rs) == 30, (g, lab, lv, len(rs))
                m = mx(rs)
                per[lv].append(float(m.mean()))
                flags[lv].append(sum(int(float(r["flag_get"])) for r in rs))
                arjm[lv].append(matches_arj(rs, lv))
                cap[lv].append(sum(1 for r in rs if int(r["length"]) >= 2000))
                x200[lv].append(int((m < 200).sum()))
                out_rows.append({"group": g, "label": lab, "mode": mode, "level": lv, "mean_max_x": round(float(m.mean()), 1),
                                 "median_max_x": float(np.median(m)), "flags_of_30": flags[lv][-1],
                                 "episodes_equal_always_right_jump": arjm[lv][-1], "episodes_at_2000_cap": cap[lv][-1],
                                 "episodes_x_lt_200": x200[lv][-1]})
        ratio = [b / a for a, b in zip(per["1-1"], per["1-2"])]
        stats["groups"][g] = {
            "labels": labels, "mode": mode, "reference": ref,
            "1-1": summ(per["1-1"]), "1-2": summ(per["1-2"]),
            "ratio_of_means": round(float(np.mean(per["1-2"]) / np.mean(per["1-1"])), 2),
            "ratio_per_seed": [round(x, 2) for x in ratio], "ratio_mean_of_seed_ratios": round(float(np.mean(ratio)), 2),
            "1-2_minus_random": round(float(np.mean(per["1-2"]) - ref_val[ref]["1-2"]), 1),
            "flags_of_30": flags, "episodes_equal_always_right_jump": arjm, "episodes_at_2000_cap": cap,
            "episodes_x_lt_200": x200,
        }
    # node vs GTX for the same DDQN settings (default reward), paired by seed
    n12 = stats["groups"]["DDQN proposal (node)"]["1-2"]["per_seed"]
    g12 = stats["groups"]["DDQN default (GTX 1080)"]["1-2"]["per_seed"]
    d = [a - b for a, b in zip(n12, g12)]
    stats["ddqn_node_minus_gtx_1-2"] = {"mean": round(float(np.mean(d)), 1), "per_seed": [round(x, 1) for x in d],
                                         "paired_ci": boot_paired(d)}
    # between groups on the node (seeds resampled independently per group, as stage-2 node_stats.py)
    G = stats["groups"]
    pairs = [("DDQN proposal (node)", "PPO 1/15, top action + eps (node)"), ("DDQN proposal (node)", "PPO 1/15, sampled (node)"),
             ("PPO 1/15, sampled (node)", "PPO 1/15, top action + eps (node)"), ("DDQN shaped (GTX 1080)", "DDQN default (GTX 1080)")]
    stats["differences"] = {}
    for a, b in pairs:
        for lv in LEVELS:
            va, vb = G[a][lv]["per_seed"], G[b][lv]["per_seed"]
            stats["differences"][f"{a} - {b} | {lv}"] = {
                "mean": round(float(np.mean(va) - np.mean(vb)), 1), "per_seed": [round(x - y, 1) for x, y in zip(va, vb)],
                "ci95_unpaired": boot_unpaired(va, vb), "ci95_paired": boot_paired([x - y for x, y in zip(va, vb)])}
    for g in G.values():
        g["share_x_lt_200_1-2"] = round(sum(g["episodes_x_lt_200"]["1-2"]) / 90, 2)
        g["episodes_at_2000_cap_1-2_total"] = sum(g["episodes_at_2000_cap"]["1-2"])
    for name, srcs in refs.items():
        src, lab, mode = srcs[0]
        rs = cell(src, lab, mode, "1-2")
        stats["references"][name]["share_x_lt_200_1-2"] = round(float((mx(rs) < 200).mean()), 2)
    stats["sources"] = "node/*/eval_levels.csv (comms branch alon/compute/results/to-baruh/2026-11-22_stage4-node/), GTX: see docstring"
    with open(HERE / "node_stage4.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    (HERE / "node_stage4_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    for g, s in stats["groups"].items():
        print(f"{g:36s} 1-1 {s['1-1']['mean']:7.1f} {s['1-1']['per_seed']}  1-2 {s['1-2']['mean']:6.1f} {s['1-2']['per_seed']}"
              f"  ratio {s['ratio_of_means']}  1-2-rand {s['1-2_minus_random']}  flags {s['flags_of_30']}  ARJ {s['episodes_equal_always_right_jump']}"
              f"  cap12 {s['episodes_at_2000_cap']['1-2']}")
    print(json.dumps(ref_val), rand_same)
    print("node-gtx ddqn 1-2", stats["ddqn_node_minus_gtx_1-2"])
    for k, v in stats["differences"].items():
        print(k, v)
    print({g: (s["share_x_lt_200_1-2"], s["episodes_at_2000_cap_1-2_total"]) for g, s in G.items()},
          {r: v["share_x_lt_200_1-2"] for r, v in stats["references"].items()})
    make_figure(stats)


if __name__ == "__main__":
    main()
