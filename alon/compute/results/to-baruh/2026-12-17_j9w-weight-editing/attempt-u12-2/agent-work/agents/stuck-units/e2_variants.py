"""Compare variants of a 'go right in stuck states' W9 edit on units 322,349,367,379.
Reports: stuck coverage, inter/normal changes, natural releases at pipe fronts, and post-press (rising) decisions."""
import numpy as np
from common import NAMES
from evaltool import evaluate, data

HAS_A = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
RIGHT = np.array([0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], bool)
d = data()
w = d["w"]
x, ep, step, act, rnd = d["x"], d["ep"], d["step"], d["act"], d["rnd"]
Qb = d["Qb"]
gb = Qb.argmax(1)
mq = Qb.max(1)
U = [322, 349, 367, 379]
S = d["Hb"][:, U].sum(1)

# deficits of the best right action, per cluster
print("deficit to make a right action greedy (max - best right / R+A), stuck states, by cluster")
for nm, lo, hi in [("483-560", 480, 561), ("561-600", 561, 601), ("608-640", 601, 641), ("641-712", 641, 712),
                   ("712-725", 712, 726), ("800-830", 760, 831), ("831-887", 831, 888), ("888-900", 888, 901)]:
    m = (mq < 5) & (x >= lo) & (x < hi)
    best_right = Qb[m][:, RIGHT].max(1)
    dr = mq[m] - best_right
    da = mq[m] - Qb[m, 2]
    ratio = dr / np.maximum(S[m], 1)
    print(f"  {nm:8s} n={m.sum():5d} any-right deficit med {np.median(dr):.2f} p90 {np.percentile(dr,90):.2f} p99 {np.percentile(dr,99):.2f} | "
          f"R+A deficit p99 {np.percentile(da,99):.2f} | S med {np.median(S[m]):.1f} | (any-right deficit / S) p99 {np.percentile(ratio,99):.3f}")

# pipe-front positions and press events
fronts = [(586, 595), (712, 723), (888, 899)]
front = np.zeros(len(x), bool)
for lo, hi in fronts:
    front |= (x >= lo) & (x <= hi)
press_next = []  # decisions within 1..6 after a press at a front (rising)
release_before = []  # greedy non-A decision immediately before a press at a front
for i in range(1, len(x)):
    if ep[i] != ep[i - 1] or not front[i]:
        continue
    if HAS_A[act[i]] and not HAS_A[act[i - 1]]:
        if not rnd[i - 1]:
            release_before.append(i - 1)
        for k in range(1, 7):
            j = i + k
            if j < len(x) and ep[j] == ep[i]:
                press_next.append(j)
press_next = np.array(sorted(set(press_next)))
release_before = np.array(release_before)
print(f"\nrising decisions after presses at pipe fronts: {len(press_next)}; greedy releases right before presses: {len(release_before)}")


def report(label, rows, delta):
    wn = {k: v.copy() for k, v in w.items()}
    for r in rows:
        for h in U:
            wn["9.weight"][r, h] += np.float32(delta)
    out = evaluate(wn, label)
    gn = out["gn"]
    cnt = np.bincount(gn[mq < 5], minlength=12)
    print("  stuck new greedy:", {NAMES[a]: int(cnt[a]) for a in np.argsort(-cnt) if cnt[a]})
    # rising states: keep A?
    rb = gb[press_next]
    rn = gn[press_next]
    print(f"  rising states: base greedy has A {HAS_A[rb].mean():.2f}, new greedy has A {HAS_A[rn].mean():.2f}; "
          f"new non-A among them: {[(int(ep[j]), int(step[j]), NAMES[rn[k]]) for k, j in enumerate(press_next) if not HAS_A[rn[k]]]}")
    # natural releases preserved?
    kept = ~HAS_A[gn[release_before]]
    print(f"  natural releases before presses preserved: {kept.sum()}/{len(release_before)}  "
          f"{[(int(ep[j]), int(step[j]), NAMES[gb[j]] + '->' + NAMES[gn[j]]) for j in release_before]}")
    # all greedy non-A decisions at pipe fronts (stuck+inter): how many remain non-A
    m = front & (mq <= 40)
    print(f"  pipe-front stuck/inter states n={m.sum()}: base non-A greedy {(~HAS_A[gb[m]]).sum()}, new non-A greedy {(~HAS_A[gn[m]]).sum()}")
    return out


report("V1: R+A only, delta 0.05", [2], 0.05)
report("V2: all right (R, R+A, R+B, R+A+B), delta 0.05", [1, 2, 3, 4], 0.05)
report("V3: R+A and R+B, delta 0.05", [2, 3], 0.05)
report("V4: R+A and R+A+B, delta 0.05", [2, 4], 0.05)
