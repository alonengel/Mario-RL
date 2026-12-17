"""Find release->press events (potential jump starts) near pipes and what happened next."""
import numpy as np
from common import load, NAMES

SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HAS_A = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
d = load()
q, x, ep, step, act, rnd = d["q"], d["x"], d["ep"], d["step"], d["act"], d["rnd"]
mq = q.max(1)
# pipe blocking positions: pipe1 ~434, pipe2 ~594, pipe3 ~722, pipe4 ~898
for name, lo, hi, over in (("pipe2", 586, 595, 612), ("pipe3", 712, 723, 740), ("pipe4", 888, 899, 916)):
    print(f"\n===== {name}: release->press events with x in [{lo},{hi}]")
    n_ev = n_over = 0
    for i in range(1, len(x)):
        if ep[i] != ep[i - 1]:
            continue
        if not (lo <= x[i] <= hi):
            continue
        if HAS_A[act[i]] and not HAS_A[act[i - 1]]:
            m = np.flatnonzero((ep == ep[i]) & (step >= step[i]) & (step < step[i] + 14))
            got = (x[m] >= over).any()
            n_ev += 1
            n_over += got
            # how many consecutive A-decisions after the press
            k = 0
            for j in m:
                if HAS_A[act[j]]:
                    k += 1
                else:
                    break
            seq = " ".join(f"{x[j]}:{SHORT[act[j]]}{'*' if rnd[j] else ''}:{mq[j]:.0f}" for j in m)
            print(f" ep {ep[i]:2d} step {step[i]:4d} prev {SHORT[act[i-1]]}{'*' if rnd[i-1] else ''} Aheld {k:2d} over={got}  | {seq}")
    print(f" events {n_ev}, got over {n_over}")
