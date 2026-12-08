"""B0 statistics from jobs/*.csv (tolerates missing networks): metrics.csv, summary.json, fig_recolor.png.

Score = mean max_x of a network's 30 episodes. Group = mean, sample SD, bootstrap 95% CI over its 3 seeds.
"about random or below" = group mean <= random play + 100 (our cut-off, set before the results were in).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "project" / "src"))
from innovation_eval import PROTOCOL, TEST_SEED, read_csv, seed_stats, write_csv  # noqa: E402

CONDITIONS = ("control", "brightness_0.8", "dark_sky", "palette_1-2", "inverted")
TITLES = {"stage2_ddqn": "DDQN (stage 2)", "ddqn_nstep3_dueling": "DDQN 3-step + dueling",
          "s6_ppo_nr": "PPO, reward norm.", "ppo_g09": "PPO, gamma 0.9", "ppo_6levels": "PPO, trained on 6 levels"}
SAME = ("episode", "max_x", "length", "return", "flag_get", "jump_frac")


def key(rows):
    return [tuple(float(r[k]) for k in SAME) for r in sorted(rows, key=lambda r: int(r["episode"]))]


def main():
    nets = {}
    for f in sorted((HERE / "jobs").glob("*.csv")):
        rows = read_csv(f)
        r = rows[0]
        nets.setdefault((r["group"], r["mode"], r["network"]), {})[r["condition"]] = rows
    node = {}
    for r in read_csv(HERE / "node_reference.csv"):
        node.setdefault((r["label"], r["policy_mode"]), []).append(r)

    mean = lambda rows, k: sum(float(r[k]) for r in rows) / len(rows)  # noqa: E731
    metrics, checks = [], {}
    for (g, mode, net), by in sorted(nets.items()):
        ref = node.get(("reference/random" if g == "random" else net, mode))
        checks[f"{net} {mode}"] = {
            "control_equals_plain_evaluator": key(by["control"]) == key(by["plain"]) if {"control", "plain"} <= set(by) else None,
            "control_equals_stored_node_evaluation": (key(by["control"]) == key(ref)) if ref and "control" in by else None}
        for c, rows in by.items():
            metrics.append({"group": g, "mode": mode, "network": net, "condition": c, "episodes": len(rows),
                            "score": round(mean(rows, "max_x"), 2), "flag_rate": round(mean(rows, "flag_get"), 3),
                            "jump_frac": round(mean(rows, "jump_frac"), 3)})
    write_csv(HERE / "metrics.csv", metrics)

    rnd = {m["condition"]: m["score"] for m in metrics if m["group"] == "random"}
    floor = rnd["control"]
    cells = {(m["group"], m["mode"], m["network"], m["condition"]): m for m in metrics}
    groups = {}
    for g, mode in sorted({(g, m) for g, m, _ in nets if g != "random"}):
        names = sorted(n for gg, m, n in nets if (gg, m) == (g, mode)
                       and all((g, mode, n, c) in cells for c in CONDITIONS))
        if not names:
            continue
        val = lambda c, k="score": [cells[g, mode, n, c][k] for n in names]  # noqa: E731
        groups[f"{g} {mode}"] = {"networks": names, "conditions": {}}
        for c in CONDITIONS:
            drop = seed_stats([a - b for a, b in zip(val(c), val("control"))])
            s = seed_stats(val(c))
            groups[f"{g} {mode}"]["conditions"][c] = {
                **s, "change_vs_control": drop, "about_random_or_below": s["mean"] <= floor + 100,
                "flag_rate": round(sum(val(c, "flag_rate")) / len(names), 3), "jump_frac": val(c, "jump_frac")}
    summary = {"protocol": {**PROTOCOL, "episodes": 30, "seed": TEST_SEED, "level": "1-1"}, "random_by_condition": rnd,
               "checks": checks, "groups": groups}
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

    for name, g in groups.items():
        print(f"\n{name} (n={len(g['networks'])})")
        for c, s in g["conditions"].items():
            print(f"  {c:15} {s['mean']:7.1f} SD {s['sd']} CI {s['ci95']} {s['per_seed']} change {s['change_vs_control']['mean']:+.1f} "
                  f"{s['change_vs_control']['ci95']} jump {s['jump_frac']}")
    print("\nrandom", rnd, "\nchecks", json.dumps(checks, indent=1))
    figure({n.split()[0]: g for n, g in groups.items() if not n.endswith("sampled")}, floor)


def figure(groups, floor):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = [g for g in TITLES if g in groups]
    if not order:
        return
    fig, axes = plt.subplots(1, len(order), figsize=(1.0 + 2.7 * len(order), 2.7), sharey=True, squeeze=False)
    for ax, g in zip(axes[0], order):
        for i, c in enumerate(CONDITIONS):
            s = groups[g]["conditions"][c]
            ax.plot([i] * s["n"], s["per_seed"], "o", ms=5, color="#2a78d6", mec="white", mew=0.8, zorder=3)
            ax.plot([i - 0.28, i + 0.28], [s["mean"]] * 2, color="#0b0b0b", lw=1.8, zorder=2)
        ax.axhline(floor, color="#52514e", lw=0.9, ls=(0, (4, 3)))
        ax.set_title(f"{TITLES[g]} (n = {len(groups[g]['networks'])})", fontsize=8.5)
        ax.set_xticks(range(len(CONDITIONS)), ["unchanged", "brightness\nx0.8", "dark\nsky", "1-2\npalette", "inverted"], fontsize=5.8)
        ax.set_xlim(-0.6, len(CONDITIONS) - 0.4)
        ax.grid(axis="y", color="#e1e0d9", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=7)
    axes[0][0].set_ylim(0)
    axes[0][0].set_ylabel("score on 1-1 (mean max x)", fontsize=8)
    fig.text(0.995, 0.005, "dot = one seed, bar = mean, dashed = random play", ha="right", fontsize=6.5, color="#52514e")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(HERE / "fig_recolor.png", dpi=200)
    plt.close(fig)


main()
