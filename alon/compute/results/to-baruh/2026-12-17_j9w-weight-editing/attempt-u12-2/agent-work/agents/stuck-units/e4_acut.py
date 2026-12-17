"""For an edit variant: find states where the new greedy drops A while A has been held continuously
for k<=7 decisions since the last release->press (i.e. possibly in the rising part of a jump)."""
import sys
import numpy as np
from common import NAMES
from evaltool import evaluate, data

HAS_A = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
d = data()
w = d["w"]
x, ep, step, act = d["x"], d["ep"], d["step"], d["act"]
Qb = d["Qb"]
mq = Qb.max(1)
gb = Qb.argmax(1)
N = len(x)
# k = decisions since the last press (A pressed after a non-A action) with A held on every decision since; -1 if A not held
k_since = np.full(N, -1)
for i in range(N):
    if i == 0 or ep[i] != ep[i - 1]:
        continue
    # look back from i-1
    j = i - 1
    k = 0
    while j >= 0 and ep[j] == ep[i] and HAS_A[act[j]]:
        j -= 1
        k += 1
    if k > 0 and j >= 0 and ep[j] == ep[i]:
        k_since[i] = k  # A held for k decisions before i, preceded by a release at j
U = [322, 349, 367, 379]
for spec in sys.argv[1:]:
    rows_s, delta_s = spec.split(":")
    rows = [int(r) for r in rows_s.split(",")]
    delta = float(delta_s)
    wn = {k: v.copy() for k, v in w.items()}
    for r in rows:
        for h in U:
            wn["9.weight"][r, h] += np.float32(delta)
    out = evaluate(wn, f"rows {rows} delta {delta}", verbose=False)
    gn = out["gn"]
    cut = HAS_A[gb] & ~HAS_A[gn] & (k_since >= 1) & (k_since <= 7)
    add = ~HAS_A[gb] & HAS_A[gn] & (mq > 5)
    print(f"\n== rows {rows} delta {delta}: A dropped in possibly-rising states (A held 1..7 decisions since a press): {cut.sum()}")
    for i in np.flatnonzero(cut):
        print(f"   ep {ep[i]:2d} step {step[i]:4d} x {x[i]:4d} maxQ {mq[i]:6.1f} k={k_since[i]} {NAMES[gb[i]]}->{NAMES[gn[i]]}")
    print(f"   A added (non-A greedy -> A greedy) in states with maxQ>5: {add.sum()}")
    for i in np.flatnonzero(add):
        print(f"   ep {ep[i]:2d} step {step[i]:4d} x {x[i]:4d} maxQ {mq[i]:6.1f} {NAMES[gb[i]]}->{NAMES[gn[i]]}")
