"""Distributions of candidate detector inputs in key situations (to set weights/bias by reasoning)."""
import numpy as np
from deteval import data

np.set_printoptions(precision=2, suppress=True, linewidth=220)
d = data()
F = d["feat"].astype(np.float32)
x, sx, cam, camv, pdist, ph = d["x_before"], d["sx"], d["cam"], d["camv"], d["pipe_dist"], d["pipe_h"]
q = d["q"]
ex = d["exact"]
S3 = F[:, 2538] + F[:, 2530] + F[:, 1214]
P = F[:, 2391]
P2 = F[:, 2391] + 0.5 * F[:, 2539]
row6flat = sum(F[:, c * 49 + 42 + k] for c in (54, 15) for k in range(1, 7))
sits = {
    "pinned cam614 (sx<=6)": ex & (np.abs(cam - 614) < 3) & (sx <= 6),
    "pinned cam814 (sx<=6)": ex & (np.abs(cam - 814) < 3) & (sx <= 6),
    "blocked at pipe3, cam static (x717-723, camv=0)": ex & (x >= 717) & (x <= 723) & (camv == 0),
    "blocked at pipe4, cam static (x885-899, camv=0)": ex & (x >= 885) & (x <= 899) & (camv == 0),
    "approach pipe3/4 scrolling (ph4, pd -4..60, camv>=12)": ex & (ph == 4) & (pdist >= -4) & (pdist <= 60) & (camv >= 12),
    "approach pipe2 scrolling (ph3, pd -4..60, camv>=12)": ex & (ph == 3) & (pdist >= -4) & (pdist <= 60) & (camv >= 12),
    "approach pipe1 scrolling (ph2, pd -4..60, camv>=12)": ex & (ph == 2) & (pdist >= -4) & (pdist <= 60) & (camv >= 12),
    "between pipes 3-4 static, Mario not pinned (x770-880, camv=0, sx>6)": ex & (x >= 770) & (x <= 880) & (camv == 0) & (sx > 6),
    "no pipe within 120 ahead, sx>=60": ex & (pdist > 120) & (sx >= 60),
    "level start static (x<200, camv=0)": ex & (x < 200) & (camv == 0),
    "normal running (Qmax>40, camv>=12)": ex & (q.max(1) > 40) & (camv >= 12),
}
for name, v in [("S3 = f2538+f2530+f1214", S3), ("P = f2391 (ch48 r5 c4)", P), ("P2 = f2391 + 0.5*f2539", P2),
                ("row6 flat (ch54+ch15, c1-6)", row6flat)]:
    print(f"\n=== {name}: n, p5 / p25 / p50 / p75 / p95")
    for k, m in sits.items():
        if m.sum() >= 3:
            print(f"   {k:66s} n={m.sum():5d} " + " ".join(f"{t:5.2f}" for t in np.percentile(v[m], [5, 25, 50, 75, 95])))
