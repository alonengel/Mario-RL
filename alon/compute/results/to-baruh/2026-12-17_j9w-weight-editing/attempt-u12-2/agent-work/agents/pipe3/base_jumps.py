"""All recorded 'release then press' events at the base of pipe 3 (x 716..722) and pipe 4 (x 892..898):
decision i has no A, decision i+1 has A, Mario at the base. Report the next 12 decisions and whether x passed the pipe
(x > 723 resp. x > 899) within 14 decisions."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HASA = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, x, act, rnd = t["episode"], t["step"], t["x_before"], t["action"], t["random"]
N = len(ep)
for lo, hi, passx, name in ((716, 722, 723, "pipe3"), (892, 898, 899, "pipe4")):
    print(f"=== {name}")
    for i in range(N - 15):
        if ep[i + 1] != ep[i]:
            continue
        if lo <= x[i] <= hi and lo <= x[i + 1] <= hi and not HASA[act[i]] and HASA[act[i + 1]]:
            j = np.arange(i, i + 15)
            j = j[ep[j] == ep[i]]
            passed = (x[j] > passx).any()
            # how many consecutive A decisions after the press
            k = i + 1
            hold = 0
            while k < N and ep[k] == ep[i] and HASA[act[k]]:
                hold += 1
                k += 1
            seq = " ".join(f"{SHORT[act[m]]}{'*' if rnd[m] else ''}:{x[m]}" for m in j[:12])
            print(f" ep {ep[i]:2d} step {step[i]:4d} release {SHORT[act[i]]}{'*' if rnd[i] else ''} press {SHORT[act[i+1]]}{'*' if rnd[i+1] else ''} "
                  f"hold {hold:2d} -> {'PASSED' if passed else 'no'} | {seq}")
