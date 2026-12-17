"""List the greedy-action changes of the last offline.py run that switch a no-A action into an A action (or vice
versa), grouped by episode with x ranges.  python list_flips.py [--all]"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HASA = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
o = np.load(ROOT / "work" / "agents" / "pipe3" / "offline_last.npz")
ep, step, x, qrec = t["episode"], t["step"], t["x_before"], t["q"]
g0, g1, chg = o["g0"], o["g1"], o["chg"]
sel = chg & (HASA[g0] != HASA[g1])
if "--all" in sys.argv:
    sel = chg
for e in np.unique(ep[sel]):
    m = np.flatnonzero(sel & (ep == e))
    kinds = {}
    for i in m:
        k = f"{SHORT[g0[i]]}->{SHORT[g1[i]]}"
        kinds[k] = kinds.get(k, 0) + 1
    print(f"ep {e:2d}: {len(m):4d} flips, x {x[m].min()}-{x[m].max()}, steps {step[m].min()}-{step[m].max()}, recorded maxQ max {qrec[m].max(1).max():.1f}; {kinds}")
