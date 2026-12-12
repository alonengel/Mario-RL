"""Mario's screen column per episode in an x window (confident detections only)."""
import sys
import numpy as np
call, x0, x1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
t = np.load(f"log/calls/{call}/trace.npz")
P = np.load(f"work/pos_{call}.npz")
ep, xb = t["episode"], t["x_before"]
out = []
for e in np.unique(ep):
    m = (ep == e) & (xb >= x0) & (xb <= x1) & (P["score"] > 0.85)
    if m.sum() >= 3:
        c = P["col"][m]
        out.append((int(e), int(np.median(c)), int(c.min()), int(c.max()), int(m.sum())))
print("ep: median col (min-max, n)")
print("  ".join(f"{e}:{c}({a}-{b},{n})" for e, c, a, b, n in out))
print("histogram of medians:", np.bincount([c for _, c, _, _, _ in out])[30:])
