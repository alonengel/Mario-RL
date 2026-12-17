"""goomba1: print per-episode trajectory in x range [lo, hi] with actions, random flags, Q top and some Q diffs."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
res = json.loads((ROOT / "log" / "calls" / "000" / "result.json").read_text())
ep, step, x, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
lo = int(sys.argv[1]) if len(sys.argv) > 1 else 150
hi = int(sys.argv[2]) if len(sys.argv) > 2 else 330
eps = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else range(30)
for e in eps:
    r = res["episodes"][e]
    m = np.flatnonzero((ep == e))
    # first index where x >= lo, until x > hi or end
    k = [i for i in m if lo <= x[i] <= hi]
    if not k:
        continue
    i0, i1 = k[0], k[-1]
    print(f"--- ep {e} max_x {r['max_x']} {r['end']} start {r['start_steps']}")
    out = []
    for i in range(i0, min(i1 + 2, m[-1] + 1)):
        out.append(f"{step[i]}:{x[i]}:{SHORT[act[i]]}{'*' if rnd[i] else ''}:{q[i].max():.0f}")
    for j in range(0, len(out), 10):
        print("  " + "  ".join(out[j:j + 10]))
