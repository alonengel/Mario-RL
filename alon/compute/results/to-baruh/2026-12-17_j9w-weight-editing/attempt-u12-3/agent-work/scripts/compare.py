"""Compare two scoring calls game by game. python compare.py CALL_A CALL_B"""
import json
import sys

import numpy as np

from common import ROOT


def load(c):
    return json.loads((ROOT / "log" / "calls" / f"{int(c):03d}" / "result.json").read_text())


a, b = load(sys.argv[1]), load(sys.argv[2])
print(f"call {a['call']}: score {a['score']} median {a['median']} finished {a['finished_level']}")
print(f"call {b['call']}: score {b['score']} median {b['median']} finished {b['finished_level']}")
better = worse = 0
for ra, rb in zip(a["episodes"], b["episodes"]):
    d = rb["max_x"] - ra["max_x"]
    better += d > 0
    worse += d < 0
    flag = "  +" if d > 0 else ("  -" if d < 0 else "   ")
    print(f"{flag} ep {ra['episode']:2d}: {ra['max_x']:4d} {ra['end']:10s} -> {rb['max_x']:4d} {rb['end']:10s} ({d:+5d}) "
          f"len {ra['length']:4d} -> {rb['length']:4d}")
print(f"better {better}, worse {worse}, same {len(a['episodes']) - better - worse}")
xs = np.array([r["max_x"] for r in b["episodes"]])
bins = [0, 400, 600, 760, 950, 1150, 1300, 1450, 1700, 2000, 2400, 2800, 3200, 4000]
hist = np.histogram(xs, bins=bins)[0]
print("max_x histogram (call B):", {f"{bins[i]}-{bins[i + 1]}": int(hist[i]) for i in range(len(hist)) if hist[i]})
