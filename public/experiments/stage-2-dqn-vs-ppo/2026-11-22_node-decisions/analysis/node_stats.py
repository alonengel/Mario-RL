"""Stage-2 node runs (RX 7900 XTX, 2026-11-20..22): recompute every score from eval.csv (numpy only).

    python public/experiments/stage-2-dqn-vs-ppo/2026-11-22_node-decisions/analysis/node_stats.py

Run from anywhere; paths are resolved from this file's location (repo root = 5 levels up).

Inputs (read only; Alon's results, committed in the repo under alon/compute/results/to-baruh/):
  2026-11-21_stage2-ddqn-1M/stage2_ddqn_s{0,1,2}/           DDQN, agreed settings (decisions 1-7)
  2026-11-21_stage2-ppo-1M/stage2_ppo_s{0,1,2}/             PPO reward scale 1.0 (now an ablation)
  2026-11-22_stage2-decisions/<alt>_s{0,1,2}[_r2]/          one alternative per decision; alt9_ppo_rs15_*
                                                            = the PPO MAIN runs (decision 9: 1/15)
  2026-11-22_stage2-decisions/finals.csv                    Alon's per-run table (cross-checked here)
  2026-11-22_stage2-decisions/eval-variants/*/eval_variants.csv.gz   decisions 5 and 8 (re-evaluated
                                                            checkpoints; summary_variants.json cross-checked)
  public/experiments/stage-2-dqn-vs-ppo/2026-11-21_main-gtx1080-prelim/*/eval.csv   GTX 1080 replication

Score of a run (decision 5) = mean max_x over the episodes of its LAST 3 eval points (3 x 10 = 30
episodes); completions = episodes with flag_get among those 30. Per variant: mean, sample std (n-1)
over the 3 seeds, and a seed-bootstrap 95% CI of the mean. Bootstrap: B = 10,000 resamples of the
seed values with replacement, percentile interval, a fresh np.random.default_rng(0) per interval
(so every interval is reproducible on its own); a difference resamples both groups independently.
With n = 3 there are only 10 distinct resampled means per group: the CIs are crude, the seed-by-seed
ordering is the robust statement.

Outputs (this folder): scores.csv (one row per run / eval variant), groups.csv (one row per variant),
curves.csv (seed-mean eval max_x per point and variant), seed_stats.json (CIs, differences,
cross-checks, PPO stability), fig_stage2_node.png (2 panels: eval curve, training curve).
"""
from __future__ import annotations

import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
ALON = REPO / "alon" / "compute" / "results" / "to-baruh"
DEC = ALON / "2026-11-22_stage2-decisions"
GTX = REPO / "public" / "experiments" / "stage-2-dqn-vs-ppo" / "2026-11-21_main-gtx1080-prelim"
B = 10_000
FINAL_POINTS = 3
FLAG_X = 3161  # max_x of a completed 1-1 episode in every run here

# variant id -> (decision, label, algo, [run folders])
VARIANTS = {
    "ddqn_main": ("main", "DDQN, agreed settings (2 actions)", "ddqn",
                  [ALON / "2026-11-21_stage2-ddqn-1M" / f"stage2_ddqn_s{s}" for s in range(3)]),
    "ppo_main_rs15": ("main/9", "PPO, reward scale 1/15 (agreed)", "ppo",
                      [DEC / f"alt9_ppo_rs15_s{s}" for s in range(3)]),
    "ppo_rs1": ("9", "PPO, reward scale 1.0 (ablation)", "ppo",
                [ALON / "2026-11-21_stage2-ppo-1M" / f"stage2_ppo_s{s}" for s in range(3)]),
    "ddqn_eps01_100k": ("1", "DDQN eps linear to 0.1 at 100k", "ddqn",
                        [DEC / f"alt1_ddqn_e01at100k_s{s}" for s in range(3)]),
    "ddqn_eps01_200k": ("1", "DDQN eps linear to 0.1 at 200k", "ddqn",
                        [DEC / f"alt1_ddqn_e01at200k_s{s}" for s in range(3)]),
    "ddqn_eps_tutorial": ("1", "DDQN eps tutorial (x0.99999975/step)", "ddqn",
                          [DEC / f"alt1_ddqn_tutorial_s{s}" for s in range(3)]),
    "ddqn_gamma099": ("2", "DDQN gamma 0.99", "ddqn", [DEC / f"alt2_ddqn_g099_s{s}" for s in range(3)]),
    "ddqn_7actions": ("3", "DDQN SIMPLE_MOVEMENT (7 actions)", "ddqn",
                      [DEC / f"alt3_ddqn_7act_s{s}_r2" for s in range(3)]),
    "ppo_16env": ("6", "PPO 16 envs (scale 1.0)", "ppo", [DEC / f"alt6_ppo_16env_s{s}" for s in range(3)]),
    "ppo_naturecnn": ("6", "PPO SB3 NatureCNN (scale 1.0)", "ppo",
                      [DEC / f"alt6_ppo_naturecnn_s{s}" for s in range(3)]),
    "gtx_ddqn": ("replication", "DDQN, GTX 1080 (same settings)", "ddqn",
                 [GTX / f"ddqn_default_1-1_s{s}" for s in range(3)]),
    "gtx_ppo_rs1": ("replication", "PPO scale 1.0, GTX 1080", "ppo",
                    [GTX / f"ppo_default_1-1_s{s}" for s in range(3)]),
}
# eval variants on saved checkpoints: id -> (decision, label, group folder, variant name, run prefix)
EVAL_VARIANTS = {
    "ddqn_eval_starts_actions": ("5", "DDQN, start_mode=actions", "evalvar_ddqn_s012", "starts_actions"),
    "ddqn_eval_sticky": ("5", "DDQN, sticky actions p=0.25", "evalvar_ddqn_s012", "sticky"),
    "ppo_rs1_eval_starts_actions": ("5", "PPO 1.0, start_mode=actions", "evalvar_ppo_s012", "starts_actions"),
    "ppo_rs1_eval_sticky": ("5", "PPO 1.0, sticky actions p=0.25", "evalvar_ppo_s012", "sticky"),
    "ppo_rs1_eval_sampled": ("8", "PPO 1.0, sampled actions", "evalvar_ppo_s012", "sampled"),
    "ppo_main_rs15_eval_sampled": ("8", "PPO 1/15, sampled actions", "evalvar_ppo_rs15_s012", "sampled"),
}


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
    """{train_step: [rows]} in step order."""
    by = {}
    for r in rows:
        by.setdefault(int(r["train_step"]), []).append(r)
    return dict(sorted(by.items()))


def final_window(rows):
    by = points(rows)
    steps = list(by)[-FINAL_POINTS:]
    eps = [r for s in steps for r in by[s]]
    mx = np.array([fnum(r["max_x"]) for r in eps])
    flags = int(sum(int(float(r["flag_get"])) for r in eps))
    distinct = len({(r["return"], r["length"], r["max_x"]) for r in eps})
    return {
        "eval_points": len(by), "final_steps": steps, "final_episodes": len(eps),
        "score": float(mx.mean()), "median": float(np.median(mx)), "completions": flags,
        "completion_rate": flags / len(eps), "share_x_gt_1000": float((mx > 1000).mean()),
        "distinct": distinct,
        "first_point_ge_1000": next((s for s, rs in by.items()
                                     if np.mean([fnum(r["max_x"]) for r in rs]) >= 1000), None),
        "eval_flags_all_points": int(sum(int(float(r["flag_get"])) for r in rows)),
        "curve": {s: float(np.mean([fnum(r["max_x"]) for r in rs])) for s, rs in by.items()},
    }


def interval(vals_list, diff=False):
    rng = np.random.default_rng(0)
    if not diff:
        x = np.asarray(vals_list, float)
        m = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)
    else:
        a, b = (np.asarray(v, float) for v in vals_list)
        m = a[rng.integers(0, len(a), size=(B, len(a)))].mean(1) - b[rng.integers(0, len(b), size=(B, len(b)))].mean(1)
    return [round(float(np.percentile(m, 2.5)), 1), round(float(np.percentile(m, 97.5)), 1)]


def desc(vals):
    x = np.asarray(vals, float)
    return {"values": [round(float(v), 1) for v in x], "mean": round(float(x.mean()), 1),
            "std": round(float(x.std(ddof=1)), 1), "ci95": interval(x)}


def ppo_stability(run_dir: Path):
    p = run_dir / "progress.csv.gz"
    if not p.exists():
        p = run_dir / "progress.csv"
    if not p.exists():
        return None
    rows = read_rows(p)
    kl = np.array([fnum(r.get("train/approx_kl")) for r in rows])
    ent = -np.array([fnum(r.get("train/entropy_loss")) for r in rows])
    ok = ~np.isnan(ent)
    return {"updates": int(ok.sum()), "max_approx_kl": round(float(np.nanmax(kl)), 4),
            "min_entropy": round(float(np.nanmin(ent)), 4),
            "updates_entropy_lt_0.1": int((ent[ok] < 0.1).sum()),
            "final_entropy": round(float(ent[ok][-1]), 4)}


def training_curve(run_dir: Path, window=100):
    p = run_dir / "metrics.csv.gz"
    if not p.exists():
        p = run_dir / "metrics.csv"
    if not p.exists():
        return None
    rows = read_rows(p)
    key = "global_step" if "global_step" in rows[0] else "steps"
    pairs = sorted((fnum(r[key]), fnum(r["max_x"])) for r in rows)
    st = np.array([a for a, _ in pairs])
    mx = np.array([b for _, b in pairs])
    if len(mx) < window:
        return None
    c = np.convolve(mx, np.ones(window) / window, mode="valid")
    return st[window - 1:], c, float(mx[-window:].mean())


def main():
    out = {"bootstrap": {"B": B, "rng": "fresh np.random.default_rng(0) per interval", "method":
                         "percentile; seeds resampled with replacement; differences resample groups independently"},
           "score": "mean max_x over the episodes of the last 3 eval points (30 episodes per run)"}
    run_rows, groups, curves, scores = [], [], {}, {}
    stab = {}
    train_curves = {}
    for vid, (dec, label, algo, dirs) in VARIANTS.items():
        vals = []
        for s, d in enumerate(dirs):
            ev = read_rows(d / "eval.csv")
            fw = final_window(ev)
            sm = json.loads((d / "summary.json").read_text(encoding="utf-8"))
            tot = sm.get("totals") or {}
            fe = (sm.get("final_eval") or {}).get("aggregate") or {}
            st = ppo_stability(d) if algo == "ppo" else None
            if st:
                stab.setdefault(vid, []).append(st)
            if vid in ("ddqn_main", "ppo_main_rs15", "ppo_rs1", "ddqn_7actions"):
                tc = training_curve(d)
                if tc:
                    train_curves.setdefault(vid, []).append(tc)
            run_rows.append({
                "decision": dec, "variant": vid, "label": label, "run": d.name, "seed": s,
                "commit": (sm.get("git") or {}).get("commit"),
                "device": (sm.get("device") or {}).get("name"),
                "eval_points": fw["eval_points"], "final_steps": " ".join(map(str, fw["final_steps"])),
                "score_last3_mean_max_x": round(fw["score"], 1), "median_max_x": fw["median"],
                "completions_of_30": fw["completions"], "completion_rate": round(fw["completion_rate"], 4),
                "share_x_gt_1000": round(fw["share_x_gt_1000"], 3), "distinct_of_30": fw["distinct"],
                "first_eval_point_mean_ge_1000": fw["first_point_ge_1000"] or f">{list(fw['curve'])[-1]}",
                "eval_flags_all_points": fw["eval_flags_all_points"],
                "summary_final_eval_max_x_mean": fe.get("max_x_mean"),
                "train_flag_gets": tot.get("flag_gets"), "train_steps_per_s": tot.get("train_steps_per_s"),
                "wall_time_s": tot.get("wall_time_s"),
                "ppo_max_approx_kl": st["max_approx_kl"] if st else "", "ppo_min_entropy": st["min_entropy"] if st else "",
                "ppo_updates_entropy_lt_0.1": st["updates_entropy_lt_0.1"] if st else "",
            })
            vals.append(fw["score"])
            # align PPO steps (50,176 ...) to the nearest 50k for the seed-mean curve
            for step, v in fw["curve"].items():
                key = int(round(step / 10_000.0) * 10_000) if step < 50_000 else int(round(step / 50_000.0) * 50_000)
                curves.setdefault(vid, {}).setdefault(key, []).append(v)
        scores[vid] = vals
        rr = [r for r in run_rows if r["variant"] == vid]
        d_ = desc(vals)
        groups.append({"decision": dec, "variant": vid, "label": label, "n": len(vals),
                       "seed_scores": " / ".join(f"{v:.1f}" for v in vals), "mean": d_["mean"], "std": d_["std"],
                       "ci95_lo": d_["ci95"][0], "ci95_hi": d_["ci95"][1],
                       "completions_total_of_90": sum(r["completions_of_30"] for r in rr),
                       "seeds_with_completion": sum(1 for r in rr if r["completions_of_30"] > 0)})

    # eval variants (decisions 5 and 8), same score rule on re-evaluated checkpoints
    evcheck = []
    for vid, (dec, label, folder, variant) in EVAL_VARIANTS.items():
        rows = read_rows(DEC / "eval-variants" / folder / "eval_variants.csv.gz")
        sv = json.loads((DEC / "eval-variants" / folder / "summary_variants.json").read_text(encoding="utf-8"))
        runs = sorted({r["run"] for r in rows if r["variant"] == variant})
        vals, comps = [], 0
        for s, run in enumerate(runs):
            fw = final_window([r for r in rows if r["run"] == run and r["variant"] == variant])
            vals.append(fw["score"])
            comps += fw["completions"]
            ref = next((f for f in sv["finals"] if f["run"] == run and f["variant"] == variant), None)
            evcheck.append({"variant": vid, "run": run, "mine": round(fw["score"], 1),
                            "summary_variants": ref and ref["max_x_mean"],
                            "match": bool(ref) and abs(round(fw["score"], 1) - ref["max_x_mean"]) < 0.051})
            run_rows.append({"decision": dec, "variant": vid, "label": label, "run": run.split("/")[0], "seed": s,
                             "commit": sv["settings"].get("src"), "eval_points": fw["eval_points"],
                             "final_steps": " ".join(map(str, fw["final_steps"])),
                             "score_last3_mean_max_x": round(fw["score"], 1), "median_max_x": fw["median"],
                             "completions_of_30": fw["completions"], "completion_rate": round(fw["completion_rate"], 4),
                             "share_x_gt_1000": round(fw["share_x_gt_1000"], 3), "distinct_of_30": fw["distinct"],
                             "eval_flags_all_points": fw["eval_flags_all_points"]})
            for step, v in fw["curve"].items():
                key = int(round(step / 10_000.0) * 10_000) if step < 50_000 else int(round(step / 50_000.0) * 50_000)
                curves.setdefault(vid, {}).setdefault(key, []).append(v)
        scores[vid] = vals
        d_ = desc(vals)
        groups.append({"decision": dec, "variant": vid, "label": label, "n": len(vals),
                       "seed_scores": " / ".join(f"{v:.1f}" for v in vals), "mean": d_["mean"], "std": d_["std"],
                       "ci95_lo": d_["ci95"][0], "ci95_hi": d_["ci95"][1], "completions_total_of_90": comps,
                       "seeds_with_completion": None})
    out["eval_variant_crosscheck"] = evcheck

    # cross-check with Alon's finals.csv
    fin = {r["run"]: r for r in read_rows(DEC / "finals.csv")}
    xc = []
    for r in run_rows:
        f = fin.get(r["run"])
        if not f or r["variant"].startswith(("gtx", )) or "_eval_" in r["variant"]:
            continue
        xc.append({"run": r["run"], "mine": r["score_last3_mean_max_x"], "finals_csv": float(f["score_last3_mean_max_x"]),
                   "completion_mine": r["completion_rate"], "completion_finals": float(f["completion_last3"]),
                   "eval_points_mine": r["eval_points"], "eval_points_finals": int(f["eval_points"]),
                   "commit_summary": r["commit"], "commit_finals": f["commit"],
                   "kl_mine": r.get("ppo_max_approx_kl"), "kl_finals": f["ppo_max_approx_kl"],
                   "ent_mine": r.get("ppo_min_entropy"), "ent_finals": f["ppo_min_entropy"]})
    def same(a, b, tol):
        if a in ("", None) and b in ("", None):
            return True
        return abs(float(a) - float(b)) <= tol
    mism = [x for x in xc if not (same(x["mine"], x["finals_csv"], 0.051)
                                  and same(x["completion_mine"], x["completion_finals"], 0.0001)
                                  and x["eval_points_mine"] == x["eval_points_finals"]
                                  and x["commit_summary"] == x["commit_finals"]
                                  and same(x["kl_mine"], x["kl_finals"], 0.00011)
                                  and same(x["ent_mine"], x["ent_finals"], 0.00011))]
    out["finals_csv_crosscheck"] = {"runs_compared": len(xc), "mismatches": mism}
    sfe = [{"run": r["run"], "mine": r["score_last3_mean_max_x"], "summary": r.get("summary_final_eval_max_x_mean")}
           for r in run_rows if r.get("summary_final_eval_max_x_mean") is not None
           and abs(r["score_last3_mean_max_x"] - r["summary_final_eval_max_x_mean"]) > 0.051]
    out["summary_final_eval_mismatches"] = sfe

    out["groups"] = {g["variant"]: {**desc(scores[g["variant"]]), "label": g["label"], "decision": g["decision"],
                                    "completions_total_of_90": g["completions_total_of_90"]} for g in groups}
    pairs = {
        "ddqn_main - ppo_main_rs15 (PRIMARY)": ("ddqn_main", "ppo_main_rs15"),
        "ddqn_main - ppo_main_rs15_eval_sampled": ("ddqn_main", "ppo_main_rs15_eval_sampled"),
        "ddqn_main - ppo_rs1": ("ddqn_main", "ppo_rs1"),
        "ppo_main_rs15 - ppo_rs1 (decision 9)": ("ppo_main_rs15", "ppo_rs1"),
        "ddqn_7actions - ddqn_main (decision 3)": ("ddqn_7actions", "ddqn_main"),
        "ddqn_main - ddqn_gamma099 (decision 2)": ("ddqn_main", "ddqn_gamma099"),
        "ddqn_main - ddqn_eps01_200k (decision 1)": ("ddqn_main", "ddqn_eps01_200k"),
        "ppo_main_rs15_eval_sampled - ppo_main_rs15 (decision 8)": ("ppo_main_rs15_eval_sampled", "ppo_main_rs15"),
        "ppo_rs1_eval_sampled - ppo_rs1 (decision 8)": ("ppo_rs1_eval_sampled", "ppo_rs1"),
        "ddqn_main(node) - gtx_ddqn": ("ddqn_main", "gtx_ddqn"),
        "ppo_rs1(node) - gtx_ppo_rs1": ("ppo_rs1", "gtx_ppo_rs1"),
        "gtx_ddqn - ppo_main_rs15 (cross-card)": ("gtx_ddqn", "ppo_main_rs15"),
    }
    out["differences"] = {k: {"diff_of_means": round(float(np.mean(scores[a]) - np.mean(scores[b])), 1),
                              "ci95": interval([scores[a], scores[b]], diff=True),
                              "per_seed_paired": [round(x - y, 1) for x, y in zip(scores[a], scores[b])],
                              "all_a_above_all_b": bool(min(scores[a]) > max(scores[b]))}
                          for k, (a, b) in pairs.items()}
    out["ppo_stability"] = stab
    out["training_last100_max_x"] = {k: [round(t[2], 1) for t in v] for k, v in train_curves.items()}

    # curves: seed mean per point
    allsteps = sorted({s for v in curves.values() for s in v})
    with open(HERE / "curves.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["train_step_aligned"] + list(curves))
        for s in allsteps:
            w.writerow([s] + [round(float(np.mean(curves[v][s])), 1) if s in curves[v] and len(curves[v][s]) == 3 else ""
                              for v in curves])
    cols = list(dict.fromkeys(k for r in run_rows for k in r))
    with open(HERE / "scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(run_rows)
    with open(HERE / "groups.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(groups[0]))
        w.writeheader()
        w.writerows(groups)
    (HERE / "seed_stats.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    make_figure(curves, train_curves)
    for g in groups:
        print(f"{g['decision']:>11} {g['variant']:<28} {g['seed_scores']:<26} {g['mean']:8.1f} ± {g['std']:6.1f} "
              f"[{g['ci95_lo']}, {g['ci95_hi']}] comp {g['completions_total_of_90']}")
    for k, v in out["differences"].items():
        print(f"{k:<55} {v['diff_of_means']:+8.1f} {v['ci95']} per seed {v['per_seed_paired']} all>all {v['all_a_above_all_b']}")
    print("finals.csv mismatches:", json.dumps(mism, indent=0))
    print("summary final_eval mismatches:", sfe)
    print("eval-variant cross-check all match:", all(x["match"] for x in evcheck))
    print("ppo stability:", json.dumps(stab))
    print("train last100:", out["training_last100_max_x"])


def make_figure(curves, train_curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7.5, "font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "axes.spines.top": False, "axes.spines.right": False})
    W = 8.5 / 2.54 * 2
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.5), constrained_layout=True)
    style = {"ddqn_main": ("#2a78d6", "-", "Double DQN, 2 actions (main)"),
             "ppo_main_rs15": ("#eb6834", "-", "PPO, reward x1/15 (main)"),
             "ppo_rs1": ("#eb6834", "--", "PPO, reward x1 (ablation)"),
             "ddqn_7actions": ("#1baf7a", ":", "Double DQN, 7 actions (extra)")}
    for vid, (c, ls, lab) in style.items():
        pts = curves[vid]
        st = sorted(s for s in pts if len(pts[s]) == 3)
        y = np.array([np.mean(pts[s]) for s in st])
        lo = np.array([np.min(pts[s]) for s in st])
        hi = np.array([np.max(pts[s]) for s in st])
        a1.plot(st, y, color=c, ls=ls, lw=1.3, label=lab)
        if vid in ("ddqn_main", "ppo_main_rs15"):
            a1.fill_between(st, lo, hi, color=c, alpha=0.15, lw=0)
        tcs = train_curves.get(vid) or []
        if len(tcs) == 3:
            lo_x = max(t[0][0] for t in tcs)
            hi_x = min(t[0][-1] for t in tcs)
            g = np.linspace(lo_x, hi_x, 300)
            ys = np.vstack([np.interp(g, t[0], t[1]) for t in tcs])
            a2.plot(g, ys.mean(0), color=c, ls=ls, lw=1.3, label=lab)
            if vid in ("ddqn_main", "ppo_main_rs15"):
                a2.fill_between(g, ys.min(0), ys.max(0), color=c, alpha=0.15, lw=0)
    a1.axhline(844.6, color="#52514e", lw=0.8, ls=(0, (4, 3)))
    for ax in (a1, a2):
        ax.set_xlabel("agent steps")
        ax.set_xlim(0, 1_000_000)
        ax.set_ylim(0, 2200)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: "0" if v == 0 else f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k"))
        ax.grid(axis="y", color="#e1e0d9", lw=0.6)
    a1.axvspan(875_000, 1_000_000, color="#e1e0d9", alpha=0.5, lw=0, zorder=0)
    a1.text(880_000, 2120, "final\nwindow", fontsize=6, color="#52514e", va="top")
    a1.text(300_000, 60, "dashed: random play, same eval protocol (844.6)", fontsize=6, color="#52514e")
    a1.set_ylabel("eval mean max x (10 episodes)")
    a1.set_title("(a) evaluation, seed mean (band: min-max, main arms)", fontsize=7.5)
    a2.set_ylabel("training max x (100-episode mean)")
    a2.set_title("(b) training episodes, behaviour policy", fontsize=7.5)
    a1.legend(loc="upper left", fontsize=6.3, frameon=False)
    fig.savefig(HERE / "fig_stage2_node.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
