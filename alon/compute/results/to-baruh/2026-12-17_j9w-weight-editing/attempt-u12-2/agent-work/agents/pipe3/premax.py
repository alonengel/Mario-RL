"""Split the changes of the last offline.py run into decisions taken BEFORE the episode first reached its final max_x
(these can lower the score) and AFTER (these can only raise it, since the score is the max x).
Lists the pre-max changes in detail."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HASA = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ph = np.load(ROOT / "work" / "agents" / "pipe3" / "phases.npz")
o = np.load(ROOT / "work" / "agents" / "pipe3" / "offline_last.npz")
res = json.loads((ROOT / "log" / "calls" / "000" / "result.json").read_text())
ep, step, x, qrec = t["episode"], t["step"], t["x_before"], t["q"]
g0, g1, chg, q0, q1 = o["g0"], o["g1"], o["chg"], o["q0"], o["q1"]
h, sg = ph["h"], ph["since_ground"]
N = len(ep)
premax = np.zeros(N, bool)
for e in range(30):
    m = np.flatnonzero(ep == e)
    mx = res["episodes"][e]["max_x"]
    # first index where x_before reaches within 2 px of max_x (x_before is before the decision)
    k = m[np.argmax(x[m] >= mx - 2)] if (x[m] >= mx - 2).any() else m[-1]
    premax[m[m < k]] = True
pre = chg & premax
post = chg & ~premax
print(f"changes before reaching the episode's max_x: {pre.sum()}   after: {post.sum()}")
print(f"  pre-max changes that flip A-holding: {(pre & (HASA[g0] != HASA[g1])).sum()}  (A-to-A or noA-to-noA swaps: {(pre & (HASA[g0] == HASA[g1])).sum()})")
import sys
for e in np.unique(ep[pre]):
    m = np.flatnonzero(pre & (ep == e))
    fl = m[HASA[g0[m]] != HASA[g1[m]]]
    kinds = {}
    for i in m:
        k = f"{SHORT[g0[i]]}->{SHORT[g1[i]]}"
        kinds[k] = kinds.get(k, 0) + 1
    print(f" ep {e:2d}: {len(m):3d} pre-max changes (x {x[m].min()}-{x[m].max()}), A-flips {len(fl)}: {kinds}")
    if "--detail" in sys.argv:
        for i in fl:
            print(f"      A-FLIP step {step[i]:4d} x {x[i]:4d} h {h[i]:5.0f} sg {sg[i]:2d} {SHORT[g0[i]]:4s}->{SHORT[g1[i]]:4s} "
                  f"recorded maxQ {qrec[i].max():6.1f} new margin {np.sort(q1[i])[-1] - np.sort(q1[i])[-2]:5.2f}")
