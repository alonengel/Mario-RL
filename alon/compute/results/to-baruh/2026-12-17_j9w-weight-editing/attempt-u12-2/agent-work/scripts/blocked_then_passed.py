"""Find games that stood blocked at a pipe (x stays within a small window for >= K decisions) and later passed it."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
t = np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")
ep, step, x, act, rnd = t["episode"], t["step"], t["x_before"], t["action"], t["random"]
for wall, lo, hi in ((736, 715, 723), (912, 890, 899)):
    print(f"=== pipe at {wall}: blocked window x in [{lo},{hi}]")
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e)
        xs = x[m]
        inwin = (xs >= lo) & (xs <= hi)
        if inwin.sum() < 3:
            continue
        passed = np.flatnonzero(xs > wall + 20)
        first_in = np.flatnonzero(inwin)[0]
        if passed.size and passed[0] > first_in:
            j = passed[0]
            seg = m[max(first_in, j - 25): j + 2]
            print(f"ep {e}: {inwin.sum()} decisions in window, passed at step {step[m[j]]}")
            print("   " + " ".join(f"{x[i]}:{SHORT[act[i]]}{'*' if rnd[i] else ''}" for i in seg))
        else:
            print(f"ep {e}: {inwin.sum()} decisions in window, never passed (max x {xs.max()})")
