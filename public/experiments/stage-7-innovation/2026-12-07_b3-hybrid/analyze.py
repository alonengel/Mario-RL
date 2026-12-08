"""B3 statistics from jobs/*.csv: metrics.csv, summary.json, fig_hybrid.png (tolerates missing jobs).

Score = mean max_x of 30 episodes; mean, sample SD and bootstrap 95% CI over the seed pairs.
Continue criterion (fixed): the hybrid beats the better parent by more than the between-seed SD. Read here
(set before any result) as, per level: better parent = the higher 3-seed mean, SD = the larger of the
hybrid's and that parent's sample SDs. 1-1 is the primary level.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path(globals().get("OUT") or HERE)  # eval_hybrid.py sets it for test runs elsewhere
sys.path.insert(0, str(HERE.parents[2] / "project" / "src"))
from innovation_eval import PROTOCOL, TEST_SEED, TUNE_SEED, read_csv, seed_stats, write_csv  # noqa: E402

SAME = ("episode", "max_x", "length", "return", "flag_get", "jump_frac")
NAMES = {"parent_ppo": "PPO parent", "parent_ddqn": "DDQN parent"}


def key(rows):
    return [tuple(float(r[k]) for k in SAME) for r in sorted(rows, key=lambda r: int(r["episode"]))]


def main():
    jobs = {}
    for f in sorted((OUT / "jobs").glob("*.csv")):
        rows = read_csv(f)
        r = rows[0]
        jobs[int(r["seed"]), r["level"], r["pair"], r["variant"]] = rows
    metrics, scores = [], {}
    for (seed, level, pair, variant), rows in sorted(jobs.items()):
        m = {"seed": seed, "level": level, "pair": pair, "variant": variant, "scale": rows[0]["scale"],
             "score": round(sum(float(r["max_x"]) for r in rows) / len(rows), 2),
             "flag_rate": round(sum(int(r["flag_get"]) for r in rows) / len(rows), 3)}
        for k in ("parents_disagree", "differs_from_ppo", "differs_from_ddqn"):
            m[k] = (round(sum(int(r[k]) for r in rows) / sum(int(r["decisions"]) for r in rows), 4)
                    if "decisions" in rows[0] else "")
        metrics.append(m)
        scores.setdefault((seed, level, variant), {})[pair] = m["score"]
    write_csv(OUT / "metrics.csv", metrics)

    node = {}
    for r in read_csv(HERE / "node_reference.csv"):
        node.setdefault((r["label"], r["level"]), []).append(r)
    checks = {}
    for (seed, level, pair, variant), rows in sorted(jobs.items()):
        parent = {"beta0": "parent_ppo", "pure_ddqn": "parent_ddqn"}.get(variant)
        if parent and (seed, level, pair, parent) in jobs:
            checks[f"seed{seed} {level} {pair}: {variant} = {parent}"] = key(rows) == key(jobs[seed, level, pair, parent])
        label = {"parent_ppo": "s6_ppo_nr_", "parent_ddqn": "ddqn_nstep3_dueling_"}.get(variant, "?") + pair
        if seed == TEST_SEED and (label, level) in node:
            checks[f"seed{seed} {level} {pair}: {variant} = stored node evaluation"] = key(rows) == key(node[label, level])

    cf = OUT / "chosen_beta.json"
    chosen = json.loads(cf.read_text(encoding="utf-8")) if cf.exists() else None
    pairs = sorted({p for _, _, p, _ in jobs})
    table = {f"seed{s} {lv} {v}": seed_stats([by[p] for p in pairs]) for (s, lv, v), by in scores.items()
             if set(by) == set(pairs)}
    tests = {}
    for lv in ("1-1", "1-2", "1-3"):
        hyb = f"beta{chosen['beta']:g}" if chosen else "none"
        need = [table.get(f"seed{TEST_SEED} {lv} {v}") for v in (hyb, "parent_ppo", "parent_ddqn")]
        if all(need):
            h, best = need[0], max(need[1:], key=lambda s: s["mean"])
            margin, sd = h["mean"] - best["mean"], max(h["sd"] or 0, best["sd"] or 0)
            tests[lv] = {"hybrid": h, "better_parent": NAMES["parent_ppo" if best is need[1] else "parent_ddqn"],
                         "margin": round(margin, 1), "sd": sd, "n_pairs": h["n"],
                         "criterion_met": margin > sd if h["n"] >= 3 else None,
                         "paired_margin": seed_stats([a - b for a, b in zip(h["per_seed"], best["per_seed"])])}
    summary = {"protocol": {**PROTOCOL, "episodes": 30, "tune_seed": TUNE_SEED, "test_seed": TEST_SEED},
               "pairs": pairs, "chosen": chosen, "checks": checks, "scores": table, "test": tests}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    for k, s in table.items():
        print(f"{k:32} {s['mean']:7.1f} SD {s['sd']} CI {s['ci95']} {s['per_seed']}")
    for m in metrics:
        if m["parents_disagree"] != "":
            print(f"disagree seed{m['seed']} {m['level']} {m['pair']} {m['variant']}: {m['parents_disagree']:.1%}")
    print("chosen", chosen, "\nchecks", json.dumps(checks, indent=1), "\ntest", json.dumps(tests, indent=1))
    if chosen and tests:
        figure(chosen["beta"], table, tests)


def figure(beta, table, tests):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tune = [(f"beta{b:g}", f"{b:g}") for b in (0, 0.5, 1, 2)] + [("parent_ddqn", "pure\nDDQN")]
    test = [("parent_ppo", "PPO\nparent"), (f"beta{beta:g}", f"hybrid\nbeta {beta:g}"), ("parent_ddqn", "DDQN\nparent")]
    panels = [(f"Choosing beta: 1-1, seed {TUNE_SEED}", f"seed{TUNE_SEED} 1-1", tune)]
    panels += [(f"Test: {lv}, seed {TEST_SEED}", f"seed{TEST_SEED} {lv}", test) for lv in tests]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 2.7), squeeze=False,
                             gridspec_kw={"width_ratios": [1.5] + [1] * (len(panels) - 1)}, sharey=True)
    for ax, (title, prefix, cols) in zip(axes[0], panels):
        for i, (v, _) in enumerate(cols):
            s = table[f"{prefix} {v}"]
            ax.plot([i] * s["n"], s["per_seed"], "o", ms=5, color="#2a78d6", mec="white", mew=0.8, zorder=3)
            ax.plot([i - 0.28, i + 0.28], [s["mean"]] * 2, color="#0b0b0b", lw=1.8, zorder=2)
        ax.set_title(title, fontsize=8.5)
        ax.set_xticks(range(len(cols)), [t for _, t in cols], fontsize=7)
        ax.set_xlim(-0.6, len(cols) - 0.4)
        ax.grid(axis="y", color="#e1e0d9", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=7)
    axes[0][0].set_ylim(0)
    axes[0][0].set_ylabel("score (mean max x)", fontsize=8)
    axes[0][0].set_xlabel("beta", fontsize=7.5)
    fig.text(0.995, 0.005, "dot = one seed pair, bar = mean", ha="right", fontsize=6.5, color="#52514e")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "fig_hybrid.png", dpi=200)
    plt.close(fig)


main()
