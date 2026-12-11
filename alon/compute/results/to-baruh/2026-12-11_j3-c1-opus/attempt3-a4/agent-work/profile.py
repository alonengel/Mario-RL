"""Where along the level does a hidden unit fire, and how much it pushes dQ there."""
import sys, numpy as np
sys.path.insert(0, "<packet>/work")
from contrib import load, d
t = load(sys.argv[1])
units = [int(u) for u in sys.argv[2].split(",")]
step = int(sys.argv[3]) if len(sys.argv) > 3 else 100
x = t["x_before"]
imp = np.abs(t["h"] * d).mean(0)
for u in units:
    h = t["h"][:, u]
    print(f"unit {u}: dW9={d[u]:+.3f} bias7={W7b[u] if False else 0:+.3f} mean act {h.mean():.2f} active frac {(h>0).mean():.2f} mean|contrib| {imp[u]:.3f} (rank {int((imp>imp[u]).sum())})")
    line = []
    for lo in range(0, 3200, step):
        m = (x >= lo) & (x < lo + step)
        if m.sum() == 0:
            continue
        line.append(f"{lo}:{h[m].mean():.1f}/{(h[m]>0).mean():.0%}")
    print("   ", " ".join(line))
