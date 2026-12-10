"""Build results.csv for the stage-9 Laya record from the run folders (not in git).

    python build_results.py [RUNS_ROOT]   # default A:/mario-rl/runs

Reads runs/stage-9-decision/laya/<level>/{summary.json,episodes.csv} and the stage-8 random reference
runs/stage-8-levels/random-ref/simple7/metrics.csv. Writes results.csv next to this file and prints the score.
"""
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "A:/mario-rl/runs")
LEVELS = ["1-1", "1-2", "1-3", "2-1", "3-3", "4-2", "5-1", "6-2", "6-4", "7-1"]
TEST = ["2-1", "3-3", "4-2", "5-1", "6-2", "6-4", "7-1"]

rand = {r["level"]: float(r["max_x_mean"])
        for r in csv.DictReader(open(ROOT / "stage-8-levels/random-ref/simple7/metrics.csv"))}
rows = []
for lv in LEVELS:
    d = ROOT / "stage-9-decision/laya" / lv
    s = json.loads((d / "summary.json").read_text())
    eps = list(csv.DictReader(open(d / "episodes.csv")))
    xs = [float(e["max_x"]) for e in eps]
    m = s["levels"][lv]
    r = rand.get(lv)
    rows.append({
        "level": lv, "role": "test" if lv in TEST else "extra (not in the score)",
        "n_episodes": len(eps), "max_x_mean": m["max_x_mean"], "max_x_median": statistics.median(xs),
        "max_x_std": round(statistics.stdev(xs), 2), "flags": m["flags"], "steps": m["steps"],
        "wall_time_s": m["wall_time_s"], "latency_median_ms": s["decision_latency_ms"]["median"],
        "latency_p90_ms": s["decision_latency_ms"]["p90"], "latency_n": s["decision_latency_ms"]["n"],
        "random_simple7_max_x_mean": r if r is not None else "",
        "ratio_vs_random": round(m["max_x_mean"] / r, 4) if r else "",
        "commit": s["git"]["commit"][:7],
    })
out = Path(__file__).with_name("results.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
ratios = {r["level"]: r["ratio_vs_random"] for r in rows if r["level"] in TEST}
print("score (mean of 7 test ratios):", round(statistics.mean(ratios.values()), 4))
print("score without 6-4:", round(statistics.mean(v for k, v in ratios.items() if k != "6-4"), 4))
print("total wall time s:", round(sum(r["wall_time_s"] for r in rows), 1))
