"""Print, for every game reaching x>=540, the decision sequence from x>=500 until x>=800 (or 60 decisions after x>=700)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, x, act, rnd, q = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["q"]
res = json.loads((ROOT / "log" / "calls" / "000" / "result.json").read_text())
print("first steps of ep0:", step[ep == 0][:5], "random flags:", rnd[ep == 0][:30].astype(int))
for e in range(30):
    m = np.flatnonzero(ep == e)
    if x[m].max() < 540:
        continue
    r = res["episodes"][e]
    sel = m[(x[m] >= 500)]
    first = sel[0]
    # stop when x >= 800 or 70 decisions after first
    out = []
    for i in m[m >= first][:70]:
        a = SHORT[act[i]] + ("*" if rnd[i] else "")
        out.append(f"{step[i]}:{x[i]}:{a}")
        if x[i] >= 800:
            break
    print(f"--- ep {e} max_x {r['max_x']} end {r['end']} len {r['length']}")
    for k in range(0, len(out), 12):
        print("   " + " ".join(out[k:k + 12]))
