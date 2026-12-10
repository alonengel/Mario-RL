"""Where do chosen conv features fire? usage: b6_specific.py CALL f1,f2,... [threshold]
Counts decisions with the feature above the threshold per 100-px bin of x (all recorded decisions of the call)."""
import sys

import numpy as np

call = int(sys.argv[1])
fs = [int(v) for v in sys.argv[2].split(",")]
th = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
t = np.load(f"log/calls/{call:03d}/trace.npz")
z = np.load(f"work/feat_{call:03d}.npz")
F, valid = z["feat"], z["valid"]
x = t["x_before"]
tot = np.bincount(x[valid] // 100)
print("decisions per 100-px bin:", {int(b * 100): int(c) for b, c in enumerate(tot) if c})
for f in fs:
    v = F[:, f].astype(np.float32)
    m = valid & (v > th)
    hist = np.bincount(x[m] // 100, minlength=len(tot))
    mx = [float(v[valid & (x // 100 == b)].max()) if tot[b] else 0 for b in range(len(tot))]
    print(f"feature {f} (ch {f // 49}, row {(f % 49) // 7}, col {f % 7}): > {th} in {int(m.sum())} decisions")
    print("    count (max) per bin:", {int(b * 100): f"{int(c)} ({mx[b]:.2f})" for b, c in enumerate(hist) if c})
