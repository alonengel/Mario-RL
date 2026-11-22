"""Extra checks for the 2026-11-21 preliminary stage-4 report (stdlib only).

Inputs (read only):
  eval/eval_levels.csv                          eval_generalization.py output (one row per episode)
  eval_attempt1_partial_cutoff/eval_levels.csv  the earlier, cut-off attempt (same command, fewer checkpoints)
  <main>/<run>/eval.csv                         training-time periodic eval of the 6 stage-2 main runs
Output: stats/extra_stats.json (+ printed).

1. reproduce: episodes 0-9 of the 30-episode re-eval on 1-1 vs the 10 training-time eval episodes
   of the same checkpoint (same eval seed 1000), for every DDQN checkpoint evaluated and every PPO
   final (deterministic).
2. heldout_1-1: the best-on-1-1 checkpoints were chosen on the 10 training-time episodes (= re-eval
   episodes 0-9), so their 30-episode 1-1 mean is optimistically biased. Episodes 10-29 were never used
   for selection; their mean is reported for every DDQN checkpoint.
3. failure_positions: per group x level, share of episodes with max_x < 200 (dies at the first
   obstacle; on 1-2 the Goomba pair at x ~ 180), <= 300, > 700, end_reason counts, stall/jump fractions.
4. attempt1_consistency: rows of the cut-off attempt vs the finished run (every column).
"""
import collections
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = r"A:\courses\reinforcement learning\project\runs\stage-2-dqn-vs-ppo\main-gtx1080"


def read(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mean(v):
    return round(sum(v) / len(v), 2) if v else None


def main():
    ev = read(os.path.join(HERE, "eval", "eval_levels.csv"))
    out = {}

    def ep_x(label, mode, level):
        rs = sorted((r for r in ev if r["label"] == label and r["policy_mode"] == mode and r["level"] == level),
                    key=lambda r: int(r["episode"]))
        return [float(r["max_x"]) for r in rs]

    # 1 + 2
    rep, held = {}, {}
    labels = sorted({(r["label"], r["policy_mode"], int(r["train_step"] or 0)) for r in ev
                     if not r["label"].startswith("reference")})
    for label, mode, step in labels:
        algo, seed = label.split("_")[0], label.split("_")[1][1:]
        run = f"{algo}_default_1-1_s{seed}"
        tr = read(os.path.join(MAIN, run, "eval.csv"))
        x = ep_x(label, mode, "1-1")
        if algo == "ppo" and mode == "deterministic":
            step = max(int(r["train_step"]) for r in tr)
        if (algo == "ddqn") or (mode == "deterministic"):
            t = [float(r["max_x"]) for r in tr if int(r["train_step"]) == step]
            rep[f"{label}|{mode}"] = {"train_step": step, "train_eval_10": t, "reeval_ep0_9": x[:10],
                                      "identical": t == x[:10]}
        if algo == "ddqn":
            held[label] = {"ep0_9_mean": mean(x[:10]), "ep10_29_mean": mean(x[10:]), "ep0_29_mean": mean(x),
                           "n_heldout": len(x[10:])}
    out["reproduce"] = rep
    out["heldout_1-1"] = held

    # 3
    def grp(r):
        lab = r["label"]
        if lab.startswith("reference"):
            return lab
        kind = "best-on-1-1" if "best-on-1-1" in lab else "final"
        return f"{lab.split('_')[0]}_{kind}_{r['policy_mode']}"

    g = collections.defaultdict(list)
    for r in ev:
        g[f"{grp(r)}|{r['level']}"].append(r)
    fp = {}
    for k in sorted(g):
        rs = g[k]
        x = [float(r["max_x"]) for r in rs]
        n = len(x)
        fp[k] = {"n": n,
                 "share_x_lt_200": round(sum(v < 200 for v in x) / n, 4),
                 "share_x_le_300": round(sum(v <= 300 for v in x) / n, 4),
                 "share_x_gt_700": round(sum(v > 700 for v in x) / n, 4),
                 "end_reason": dict(collections.Counter(r["end_reason"] for r in rs)),
                 "stall_frac_mean": round(sum(float(r["stall_frac"]) for r in rs) / n, 4),
                 "jump_frac_mean": round(sum(float(r["jump_frac"]) for r in rs) / n, 4)}
    out["failure_positions"] = fp

    # 4
    oldp = os.path.join(HERE, "eval_attempt1_partial_cutoff", "eval_levels.csv")
    if os.path.exists(oldp):
        old = read(oldp)
        key = lambda r: (r["label"], r["policy_mode"], r["level"], r["episode"])
        new = {key(r): r for r in ev}
        cols = list(old[0])  # eval_levels.csv has no wall-clock column, so every column is compared
        missing = sum(key(r) not in new for r in old)
        mism = sum(1 for r in old if key(r) in new and any(new[key(r)].get(c) != r[c] for c in cols))
        out["attempt1_consistency"] = {"rows": len(old), "missing_in_final": missing, "mismatched_rows": mism,
                                       "compared_columns": cols,
                                       "labels": sorted({r["label"] for r in old})}

    os.makedirs(os.path.join(HERE, "stats"), exist_ok=True)
    with open(os.path.join(HERE, "stats", "extra_stats.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "reproduce"}, indent=1))
    print({k: v["identical"] for k, v in rep.items()})


if __name__ == "__main__":
    main()
