"""Stage 3, limited tuning (decision 5): DDQN lr x batch grid (GTX 1080, 3 seeds) and the PPO lr x minibatch
screen (node, 1 seed).

    python public/experiments/stage-3-reward-shaping/2026-11-26_tuning-gtx1080/analysis/tuning_stats.py

numpy + matplotlib. Paths are resolved from this file (repo root = 5 levels up). Read-only inputs:
  ../gtx1080/ddqn-lr{1e-4,2.5e-4,5e-4}-b{32,64}_default_1-1_s{10,11,12}/{eval.csv,summary.json}
      DDQN grid, default reward, gamma 0.9, 1M steps, GTX 1080 (copied unchanged from the run folders)
  public/experiments/stage-6-novelty/2026-11-26_node/logs/ppo-lr{...}-b{128,256}_rs15_1-1_s10.log
      PPO screen, reward x 1/15, seed 10, node; only the console logs exist here, so the PPO score is
      the mean of the per-point "max_x mean" of the last 3 "[eval]" lines (each the exact mean of 10
      integer max_x values, printed to 0.1, so nothing is lost by rounding)

Score of a run = mean max_x over the episodes of its last 3 eval points (3 x 10 = 30 episodes), on 1-1.
Group = mean, sample std (n-1), seed-bootstrap 95% CI. Bootstrap: B = 10,000, percentile, a fresh
np.random.default_rng(0) per interval. Differences vs the default config (lr 2.5e-4, batch 32):
"paired" resamples the per-seed differences (the configs share seeds 10-12), "unpaired" resamples both
groups independently. With n = 3 there are only 10 distinct resampled means: crude.
Writes stats.json, scores.csv and fig_tuning.png next to this script.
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
RUNS = REC / "gtx1080"
LOGS = REPO / "public" / "experiments" / "stage-6-novelty" / "2026-11-26_node" / "logs"
B = 10_000
LRS = ("0.0001", "0.00025", "0.0005")
LR_LABEL = {"0.0001": "1e-4", "0.00025": "2.5e-4", "0.0005": "5e-4"}
DDQN_BATCH = ("32", "64")
PPO_MB = ("128", "256")
SEEDS = (10, 11, 12)
DEFAULT = ("0.00025", "32")       # DDQN default (stage-2/3 main runs)
PPO_ANCHOR = ("0.00025", "256")   # PPO stage-2/3 setting
RANDOM = {"1-1": 844.6, "1-2": 648.2}  # random 2-action play, mixed-start eval (stage-4 reference)
FLAG_X = 3161                       # max_x of an episode that reaches the flag on 1-1
ALON = {("0.0001", "128"): 671.1, ("0.0001", "256"): 570.4, ("0.00025", "128"): 928.5,
        ("0.00025", "256"): 664.0, ("0.0005", "128"): 1266.7, ("0.0005", "256"): 595.1}


def r1(v):
    return round(float(v), 1)


def ci(vals):
    rng = np.random.default_rng(0)
    x = np.asarray(vals, float)
    m = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)
    return [r1(np.percentile(m, 2.5)), r1(np.percentile(m, 97.5))]


def ci_unpaired(a, b):
    rng = np.random.default_rng(0)
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = a[rng.integers(0, len(a), size=(B, len(a)))].mean(1) - b[rng.integers(0, len(b), size=(B, len(b)))].mean(1)
    return [r1(np.percentile(m, 2.5)), r1(np.percentile(m, 97.5))]


def desc(vals):
    x = np.asarray(vals, float)
    return {"per_seed": [r1(v) for v in x], "mean": r1(x.mean()), "std": r1(x.std(ddof=1)), "ci95": ci(x)}


def diff(a, b):
    d = [x - y for x, y in zip(a, b)]
    return {"mean": r1(np.mean(a) - np.mean(b)), "per_seed": [r1(v) for v in d],
            "ci95_paired_by_seed": ci(d), "ci95_unpaired": ci_unpaired(a, b),
            "seeds_ahead": int(sum(v > 0 for v in d))}


def ddqn_name(lr, b, s):
    return f"ddqn-lr{lr}-b{b}_default_1-1_s{s}"


def ddqn_run(lr, b, s):
    d = RUNS / ddqn_name(lr, b, s)
    with open(d / "eval.csv", encoding="utf-8", newline="") as f:
        ev = list(csv.DictReader(f))
    by: dict[int, list] = {}
    for r in ev:
        by.setdefault(int(r["train_step"]), []).append(r)
    by = dict(sorted(by.items()))
    last = list(by)[-3:]
    eps = [r for st in last for r in by[st]]
    mx = np.array([float(r["max_x"]) for r in eps])
    fl = [r for r in eps if int(float(r["flag_get"]))]
    sm = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    cfg, tot = sm["config"], sm["totals"]
    assert (cfg["agent"]["lr"], cfg["agent"]["batch_size"], cfg["run"]["seed"]) == (float(lr), int(b), s), d.name
    assert cfg["run"]["reward"] == "default" and cfg["agent"]["gamma"] == 0.9 and cfg["run"]["total_steps"] == 1_000_000
    ok_points = len(by) == 21 and all(len(v) == 10 and sorted(int(r["episode"]) for r in v) == list(range(10)) for v in by.values())
    return {
        "run": d.name, "lr": float(lr), "batch": int(b), "seed": s,
        "commit": sm["git"]["commit"][:7], "started_at": sm["started_at"], "finished_at": sm["finished_at"],
        "resumes": len(sm.get("snapshots", {}).get("resumes", [])),
        "eval_points": len(by), "eval_points_complete": ok_points, "final_steps": last,
        "score": float(mx.mean()), "median_max_x": float(np.median(mx)),
        "flags_last3_of_30": len(fl), "flag_max_x_last3": sorted({int(r["max_x"]) for r in fl}),
        "eval_flags_all_points": int(sum(int(float(r["flag_get"])) for r in ev)), "eval_episodes_all": len(ev),
        "summary_final_max_x_mean": sm["eval"]["final"]["aggregate"]["max_x_mean"],
        "train_flag_gets": tot.get("flag_gets"), "train_steps": tot.get("steps"),
        "wall_time_s": tot.get("wall_time_s"), "train_steps_per_s": tot.get("train_steps_per_s"),
        "hack_run_flags": sm.get("hacking", {}).get("run_flags"),
        "curve": {st: float(np.mean([float(r["max_x"]) for r in rs])) for st, rs in by.items()},
    }


EVAL_RE = re.compile(r"^\[eval\] step\s+(\d+) \| max_x mean\s+([\d.]+) .*?\| completion ([\d.]+)")
TRAIN_RE = re.compile(r"^step\s+(\d+) \|.*\| flags (\d+) \|")
FIN_RE = re.compile(r"finished \(total_steps\): (\d+) steps, (\d+) episodes, (\d+) rollouts, ([\d.]+) steps/s \(train\), ([\d.]+) s")


def ppo_run(lr, mb):
    p = LOGS / f"ppo-lr{lr}-b{mb}_rs15_1-1_s10.log"
    evs, last_train, fin, git = [], None, None, None
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if m := EVAL_RE.match(line):
            evs.append((int(m[1]), float(m[2]), float(m[3])))
        elif m := TRAIN_RE.match(line):
            last_train = (int(m[1]), int(m[2]))
        elif m := FIN_RE.search(line):
            fin = {"steps": int(m[1]), "episodes": int(m[2]), "rollouts": int(m[3]),
                   "train_steps_per_s": float(m[4]), "wall_time_s": float(m[5])}
        if git is None and (m := re.search(r"git=(\w+)", line)):
            git = m[1]
    last = evs[-3:]
    score = float(np.mean([e[1] for e in last]))
    return {"run": p.stem, "lr": float(lr), "minibatch": int(mb), "seed": 10, "commit": git,
            "eval_points": len(evs), "final_steps": [e[0] for e in last], "last3_point_means": [e[1] for e in last],
            "score": score, "completion_last3": [e[2] for e in last],
            "train_flags_at_last_progress_line": {"step": last_train[0], "flags": last_train[1]} if last_train else None,
            "finished": fin, "alon_reported": ALON[(lr, mb)],
            "matches_alon": abs(round(score, 1) - ALON[(lr, mb)]) < 0.051,
            "curve": {e[0]: e[1] for e in evs}}


def figure(ddqn, ppo, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.3), dpi=150, gridspec_kw={"width_ratios": [1.15, 1]})
    cols = {"32": "#2b6cb0", "64": "#c05621", "128": "#2b6cb0", "256": "#c05621"}
    for i, lr in enumerate(LRS):
        for j, b in enumerate(DDQN_BATCH):
            x = i + (j - 0.5) * 0.34
            sc = [r["score"] for r in ddqn[(lr, b)]]
            m, sd = np.mean(sc), np.std(sc, ddof=1)
            a1.errorbar(x, m, yerr=sd, fmt="_", ms=16, mew=2, color=cols[b], capsize=3, lw=1.2,
                        label=f"batch {b}" if i == 0 else None)
            a1.scatter([x] * 3, sc, s=14, color=cols[b], alpha=0.55, zorder=3, edgecolor="none")
            if (lr, b) == DEFAULT:
                a1.annotate("default", (x, m + sd), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=7)
    a1.axhline(RANDOM["1-1"], color="0.5", ls="--", lw=0.8)
    for a in (a1, a2):
        a.text(-0.45, RANDOM["1-1"] + 10, "random 844.6", fontsize=6.5, color="0.4", ha="left")
    a1.set_xticks(range(3), [LR_LABEL[l] for l in LRS])
    a1.set_xlabel("learning rate")
    a1.set_ylabel("score: mean max_x, last 3 evals (1-1)")
    a1.set_title("DDQN, GTX 1080: mean ± SD, dots = seeds 10-12", fontsize=8.5)
    a1.legend(fontsize=7, frameon=False, loc="lower left")
    for i, lr in enumerate(LRS):
        for j, mb in enumerate(PPO_MB):
            x = i + (j - 0.5) * 0.34
            v = ppo[(lr, mb)]["score"]
            a2.scatter([x], [v], s=30, marker="D", color=cols[mb], zorder=3, label=f"minibatch {mb}" if i == 0 else None)
            a2.annotate(f"{v:.0f}" + (" (anchor)" if (lr, mb) == PPO_ANCHOR else ""), (x, v), textcoords="offset points",
                        xytext=(0, 6), ha="center", fontsize=6.5)
    a2.axhline(RANDOM["1-1"], color="0.5", ls="--", lw=0.8)
    a2.set_xlim(-0.5, 2.5)
    a1.set_xlim(-0.5, 2.5)
    a2.set_xticks(range(3), [LR_LABEL[l] for l in LRS])
    a2.set_xlabel("learning rate")
    a2.set_title("PPO (reward x 1/15), node: seed 10 only", fontsize=8.5)
    a2.legend(fontsize=7, frameon=False, loc="lower right")
    lo = min(min(r["score"] for rs in ddqn.values() for r in rs), min(r["score"] for r in ppo.values())) - 80
    hi = max(max(r["score"] for rs in ddqn.values() for r in rs), max(r["score"] for r in ppo.values())) + 140
    for a in (a1, a2):
        a.set_ylim(max(0, lo), hi)
        a.tick_params(labelsize=7)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    out = {"score": "mean max_x over the episodes of the last 3 eval points (30 episodes per run), 1-1",
           "bootstrap": {"B": B, "rng": "fresh np.random.default_rng(0) per interval", "method": "percentile"},
           "references": {"random_1-1": RANDOM["1-1"], "random_1-2": RANDOM["1-2"], "flag_x": FLAG_X},
           "default_config": {"lr": 2.5e-4, "batch": 32}, "ppo_anchor": {"lr": 2.5e-4, "minibatch": 256}}
    ddqn = {(lr, b): [ddqn_run(lr, b, s) for s in SEEDS] for lr in LRS for b in DDQN_BATCH}
    sc = {k: [r["score"] for r in rs] for k, rs in ddqn.items()}
    key = lambda k: f"lr {LR_LABEL[k[0]]} / batch {k[1]}"
    out["ddqn"] = {}
    for k, rs in ddqn.items():
        g = desc(sc[k])
        g.update({"flags_last3_per_seed": [r["flags_last3_of_30"] for r in rs],
                  "flag_max_x_last3": sorted({x for r in rs for x in r["flag_max_x_last3"]}),
                  "train_flags_per_seed": [r["train_flag_gets"] for r in rs],
                  "commits": [r["commit"] for r in rs]})
        if k != DEFAULT:
            g["minus_default"] = diff(sc[k], sc[DEFAULT])
        out["ddqn"][key(k)] = g
    allsc = np.array([v for vs in sc.values() for v in vs])
    within = math.sqrt(np.mean([np.var(v, ddof=1) for v in sc.values()]))
    best = max(sc, key=lambda k: np.mean(sc[k]))
    worst = min(sc, key=lambda k: np.mean(sc[k]))
    out["ddqn_summary"] = {
        "sd_18_runs": r1(allsc.std(ddof=1)), "sd_within_config_pooled": r1(within),
        "sd_of_difference_of_two_3run_means": r1(within * math.sqrt(2 / 3)),
        "range_of_config_means": [r1(np.mean(sc[worst])), r1(np.mean(sc[best]))],
        "best_config": key(best), "worst_config": key(worst),
        "lr_marginal_mean": {LR_LABEL[lr]: r1(np.mean([v for b in DDQN_BATCH for v in sc[(lr, b)]])) for lr in LRS},
        "batch_marginal_mean": {b: r1(np.mean([v for lr in LRS for v in sc[(lr, b)]])) for b in DDQN_BATCH},
        "seed_marginal_mean": {str(s): r1(np.mean([sc[k][i] for k in sc])) for i, s in enumerate(SEEDS)},
        "seed10_minus_seeds11_12_mean": r1(np.mean([sc[k][0] for k in sc]) - np.mean([v for k in sc for v in sc[k][1:]])),
        # the seed-10 shift is not uniform across configs: per config, s10 minus the mean of s11-s12
        "seed10_minus_seeds11_12_by_config": {key(k): r1(sc[k][0] - np.mean(sc[k][1:])) for k in sc},
        "configs_where_seed10_is_lowest": [key(k) for k in sc if sc[k][0] == min(sc[k])],
        "configs_above_random_1-1": int(sum(bool(np.mean(v) > RANDOM["1-1"]) for v in sc.values())),
        "runs_below_random_1-1": [ddqn[k][i]["run"] for k in sc for i in range(3) if sc[k][i] < RANDOM["1-1"]],
        "eval_flags_last3_total": sum(r["flags_last3_of_30"] for rs in ddqn.values() for r in rs),
        "train_flags_total": sum(r["train_flag_gets"] for rs in ddqn.values() for r in rs),
    }
    ppo = {(lr, mb): ppo_run(lr, mb) for lr in LRS for mb in PPO_MB}
    out["ppo_screen"] = {f"lr {LR_LABEL[k[0]]} / minibatch {k[1]}": {kk: v for kk, v in r.items() if kk != "curve"}
                         | {"score": r1(r["score"]), "minus_anchor": r1(r["score"] - ppo[PPO_ANCHOR]["score"])}
                         for k, r in ppo.items()}
    out["ppo_summary"] = {
        "mb128_beats_mb256_at_every_lr": all(ppo[(lr, "128")]["score"] > ppo[(lr, "256")]["score"] for lr in LRS),
        "best": f"lr {LR_LABEL[max(ppo, key=lambda k: ppo[k]['score'])[0]]} / minibatch {max(ppo, key=lambda k: ppo[k]['score'])[1]}",
        "all_match_alon": all(r["matches_alon"] for r in ppo.values()),
        "mismatches": {r["run"]: [r1(r["score"]), r["alon_reported"]] for r in ppo.values() if not r["matches_alon"]},
        "any_completion_last3": any(c > 0 for r in ppo.values() for c in r["completion_last3"]),
        "note": "1 seed per cell; the seed-to-seed SD of PPO 1/15 at the anchor setting is about 200 (stage 3, seeds 0-2)",
    }
    out["checks"] = {
        "ddqn_score_equals_summary_final": all(abs(r["score"] - r["summary_final_max_x_mean"]) < 0.051
                                               for rs in ddqn.values() for r in rs),
        "ddqn_21_complete_points_10_episodes": all(r["eval_points_complete"] for rs in ddqn.values() for r in rs),
        "ddqn_final_steps": sorted({tuple(r["final_steps"]) for rs in ddqn.values() for r in rs}),
        "ddqn_commits_by_seed": {str(s): sorted({ddqn[k][i]["commit"] for k in ddqn}) for i, s in enumerate(SEEDS)},
        "ddqn_resumed_runs": {r["run"]: r["resumes"] for rs in ddqn.values() for r in rs if r["resumes"]},
        "ddqn_run_flags_empty": all(not r["hack_run_flags"] for rs in ddqn.values() for r in rs),
        "ppo_20_eval_points": all(r["eval_points"] == 20 for r in ppo.values()),
        "ppo_commits": sorted({r["commit"] for r in ppo.values()}),
    }
    out["ddqn_runs"] = [{k: v for k, v in r.items() if k != "curve"} for rs in ddqn.values() for r in rs]
    out["ddqn_curves_seed_mean"] = {key(k): {str(st): r1(np.mean([r["curve"][st] for r in rs])) for st in rs[0]["curve"]}
                                    for k, rs in ddqn.items()}
    out["ppo_curves"] = {r["run"]: {str(st): v for st, v in r["curve"].items()} for r in ppo.values()}

    with open(HERE / "scores.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["algo", "run", "lr", "batch", "seed", "commit", "resumes", "score", "flags_last3_of_30",
                    "eval_flags_all_points", "train_flags", "train_steps_per_s", "wall_time_s"])
        for rs in ddqn.values():
            for r in rs:
                w.writerow(["ddqn", r["run"], r["lr"], r["batch"], r["seed"], r["commit"], r["resumes"], r1(r["score"]),
                            r["flags_last3_of_30"], r["eval_flags_all_points"], r["train_flag_gets"],
                            r["train_steps_per_s"], r["wall_time_s"]])
        for r in ppo.values():
            tf = r["train_flags_at_last_progress_line"]
            w.writerow(["ppo", r["run"], r["lr"], r["minibatch"], r["seed"], r["commit"], "", r1(r["score"]),
                        "", "", f">={tf['flags']}" if tf else "", r["finished"]["train_steps_per_s"], r["finished"]["wall_time_s"]])
    (HERE / "stats.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    figure(ddqn, ppo, HERE / "fig_tuning.png")

    for k, rs in ddqn.items():
        g = out["ddqn"][key(k)]
        print(f"DDQN {key(k):22s} {g['per_seed']} mean {g['mean']} sd {g['std']} ci {g['ci95']} flags3 {g['flags_last3_per_seed']} "
              f"train {g['train_flags_per_seed']} {g['commits']}" + (f" | -def {g['minus_default']}" if "minus_default" in g else ""))
    print(json.dumps(out["ddqn_summary"], indent=1))
    for k, r in ppo.items():
        print(f"PPO  {r['run']:34s} {r['commit']} last3 {r['last3_point_means']} score {r['score']:.1f} alon {r['alon_reported']} "
              f"match {r['matches_alon']} compl {r['completion_last3']} trainflags {r['train_flags_at_last_progress_line']} {r['finished']}")
    print(json.dumps(out["ppo_summary"], indent=1))
    print(json.dumps(out["checks"], indent=1))


if __name__ == "__main__":
    main()
