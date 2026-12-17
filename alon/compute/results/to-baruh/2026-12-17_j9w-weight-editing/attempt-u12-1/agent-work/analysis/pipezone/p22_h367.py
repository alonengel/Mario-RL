"""Distribution of unit 367 (try1 hidden, both calls) by situation, to place a threshold for a thresholded copy that is
active in the first decisions of a standing jump at a tall-pipe base but not in normal play.
Situations: P4JUMP/P3JUMP/P2JUMP k1..k4 (A held since a take-off at the base), BASE standing (q<10), the rest split by
x region and posture. Prints percentiles and the count above candidate thresholds.
Usage: python p22_h367.py [UNIT]"""
import sys
import numpy as np
from pzc import load, HERE, HOLDS_A

U = int(sys.argv[1]) if len(sys.argv) > 1 else 367
TH = [4, 5, 6, 7]
acc = {}
for call in (0, 1):
    res, tr, z = load(call)
    c = np.load(HERE / f"cache_{call:03d}.npz")
    rows = c["rows"]
    h = c["H_try1"][:, U].astype(np.float32)
    q = c["Q_try1"]
    xb = tr["x_before"][rows]
    og = z["on_ground"][rows].astype(bool)
    act = tr["action"]
    js = z["jump_start"]
    kj = np.full(len(rows), -1)
    x0 = np.full(len(rows), -1)
    for p, i in enumerate(rows):
        for k in range(1, 6):
            j = i - k
            if j < 0 or tr["episode"][j] != tr["episode"][i] or not HOLDS_A[act[j]]:
                break
            if js[j]:
                kj[p], x0[p] = k, tr["x_before"][j]
                break
    jump = kj >= 1
    sit = {
        "P4JUMP k1-5": jump & (x0 >= 894) & (x0 <= 899),
        "P3JUMP k1-5": jump & (x0 >= 718) & (x0 <= 723),
        "P2JUMP k1-5": jump & (x0 >= 589) & (x0 <= 594),
        "base/stuck (q<10, gnd)": og & (q.max(1) < 10),
        "air q<10 not base-jump": ~og & (q.max(1) < 10) & ~jump,
        "x<590 play (q>=10)": (xb < 590) & (q.max(1) >= 10),
        "590-722 play air": (xb >= 590) & (xb < 723) & (q.max(1) >= 10) & ~og & ~jump,
        "590-722 play gnd": (xb >= 590) & (xb < 723) & (q.max(1) >= 10) & og,
        "723-898 play air": (xb >= 723) & (xb < 899) & (q.max(1) >= 10) & ~og & ~jump,
        "723-898 play gnd": (xb >= 723) & (xb < 899) & (q.max(1) >= 10) & og,
        "x>=899 (q>=10)": (xb >= 899) & (q.max(1) >= 10) & ~jump,
    }
    for k, m in sit.items():
        acc.setdefault(k, []).append(h[m])
print(f"unit {U} (try1 activations, calls 0+1)")
print(f"{'situation':26s} {'n':>5s}  p50   p90   p99   max | " + " ".join(f">{t}" for t in TH))
for k, lst in acc.items():
    v = np.concatenate(lst)
    if not v.size:
        continue
    p = np.percentile(v, [50, 90, 99, 100])
    print(f"{k:26s} {len(v):5d} {p[0]:5.1f} {p[1]:5.1f} {p[2]:5.1f} {p[3]:5.1f} | " + " ".join(f"{(v > t).sum():3d}" for t in TH))
