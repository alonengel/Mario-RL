"""Real-data values of candidate pipe features vs distance to the next pipe, per pipe, for scrolling and static states."""
import numpy as np
from deteval import data

np.set_printoptions(precision=2, suppress=True, linewidth=220)
d = data()
F = d["feat"]
x, pdist, ph, camv, sx = d["x_before"], d["pipe_dist"], d["pipe_h"], d["camv"], d["sx"]
feats = {"ch51r5c4": 2538, "ch51r5c5": 2539, "ch51r5c3": 2537, "ch48r5c4": 2391, "ch4r5c4": 235, "ch6r5c3": 332}
bins = [(-4, 0), (1, 8), (9, 16), (17, 30), (31, 45), (46, 60), (61, 80), (81, 120)]
for pipe_h, pname in [(2, "pipe1 (2 tiles, x448)"), (3, "pipe2 (3 tiles, x608)"), (4, "pipes 3/4 (4 tiles)")]:
    print(f"\n=== {pname}: median feature value by pipe distance (pd = pipe_x - (x+13)); n; [moving states: |dx3|>0]")
    for lo, hi in bins:
        m = (ph == pipe_h) & (pdist >= lo) & (pdist <= hi) & (sx >= 60)
        if m.sum() < 3:
            continue
        print(f"  pd {lo:4d}..{hi:4d} n={m.sum():4d} " + " ".join(f"{k}={np.median(F[m, f].astype(np.float32)):5.2f}" for k, f in feats.items()))
print("\n=== states with no pipe within 120 px ahead and Mario at normal position (sx>=60)")
m = ((pdist > 120)) & (sx >= 60)
print(f"  n={m.sum()} " + " ".join(f"{k}: p50={np.median(F[m, f].astype(np.float32)):4.2f} p95={np.percentile(F[m, f].astype(np.float32), 95):4.2f} p99={np.percentile(F[m, f].astype(np.float32), 99):4.2f}" for k, f in feats.items()))
print("=== pinned states (sx<=6)")
m = sx <= 6
print(f"  n={m.sum()} " + " ".join(f"{k}: p5={np.percentile(F[m, f].astype(np.float32), 5):4.2f} p50={np.median(F[m, f].astype(np.float32)):4.2f}" for k, f in feats.items()))
