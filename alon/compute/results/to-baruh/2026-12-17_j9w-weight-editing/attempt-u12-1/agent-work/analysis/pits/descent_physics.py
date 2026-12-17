"""Does holding A while falling change the fall? (SMB: once the vertical speed is >= 0 the falling gravity applies
regardless of A.) Compare, for airborne decisions that are already descending (feet row went down in the previous
decision, row <= 64 so the next picture is still airborne), the next change of the feet row with and without A,
matched on the current descent speed (previous dy). Both calls.
Usage: python descent_physics.py"""
import numpy as np
from pitlib import load, HOLDS_A

rec = []
for call in (0, 1):
    res, tr, z = load(call)
    ep, act, rb = tr["episode"], tr["action"], z["mario_row_bottom"].astype(float)
    rel = z["mario_reliable"].astype(bool)
    for i in range(1, len(ep) - 1):
        if ep[i - 1] != ep[i] or ep[i + 1] != ep[i]:
            continue
        if not (rel[i - 1] and rel[i] and rel[i + 1]):
            continue
        if not (40 <= rb[i] <= 64):
            continue
        dyp = rb[i] - rb[i - 1]
        dyn = rb[i + 1] - rb[i]
        if dyp < 1 or z["qmax"][i] < 5:
            continue
        # clean version: falling for two decisions already (no apex-phase mixing) and no landing in the next picture
        if i < 2 or ep[i - 2] != ep[i] or not rel[i - 2] or rb[i - 1] - rb[i - 2] < 1 or rb[i + 1] > 64:
            continue
        rec.append((dyp, dyn, HOLDS_A[act[i]]))
r = np.array(rec, dtype=float)
print("descending airborne decisions:", len(r))
print("prev dy | next dy with A held: n mean | without A: n mean")
for d in (1, 2, 3, 4, 5, 6, 7):
    m = r[:, 0] == d
    a = m & (r[:, 2] == 1)
    b = m & (r[:, 2] == 0)
    if a.sum() + b.sum():
        print(f"  {d}     | {int(a.sum()):4d} {r[a, 1].mean() if a.any() else float('nan'):5.2f} | {int(b.sum()):4d} {r[b, 1].mean() if b.any() else float('nan'):5.2f}")
