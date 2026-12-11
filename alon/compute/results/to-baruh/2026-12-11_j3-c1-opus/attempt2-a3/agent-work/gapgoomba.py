"""Takeoffs between pipes (x 640-735 and 768-911): distance to next pipe at takeoff, goomba distance, and what P would do."""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
for call in (2,):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
    p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz")); gp = dict(np.load(ROOT / "work" / f"goomba_{call:03d}.npz"))
    F = f["feat"].reshape(-1, 64, 7, 7); ok = f["ok"]; ep, x, a, r = t["episode"], t["x_before"], t["action"], t["random"]
    q = t["q"].astype(float); dq = q[:, 1] - q[:, 0]
    h = np.where(p["bottom"] >= 0, 72 - p["bottom"], 99); gd = np.where(gp["gcol"] >= 0, (gp["gcol"] - 44) / 0.328, 999)
    P = np.maximum(0, F[:, 9, 5, 6] + F[:, 7, 5, 6] + F[:, 63, 6, 5] - 0.15); P[~ok] = 0
    for lo, hi, pipe in [(640, 735, 736), (768, 911, 912)]:
        print(f"region {lo}-{hi} (next pipe {pipe}):")
        for i in range(1, len(x)):
            if ep[i] == ep[i - 1] and lo <= x[i] <= hi and a[i] == 1 and a[i - 1] == 0 and h[i] <= 3:
                dd = pipe - 16 - x[i]
                flag = "  <-- P would veto" if dq[i] - 3 * P[i] <= 0 else ""
                print(f"   ep{ep[i]:2d} x{x[i]} d_pipe {dd:3d} goomba {gd[i]:4.0f} dq {dq[i]:+.2f} P {P[i]:.2f}{' random' if r[i] else ''}{flag}")
