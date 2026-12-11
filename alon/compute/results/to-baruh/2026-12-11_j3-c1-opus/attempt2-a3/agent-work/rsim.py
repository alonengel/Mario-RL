"""Simulate on recorded stuck runs: with R = ReLU(10*(ch8[r5,c4]-th) - 10*ch7[r4,c3]) and dq' = dq - k*R,
when would the first release followed by a press occur? Also R's activity in the air near pipes."""
import sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
th, k = float(sys.argv[1]), float(sys.argv[2])
for call in (2,):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
    p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz"))
    F = f["feat"].reshape(-1, 64, 7, 7); ok = f["ok"]; ep, x, a = t["episode"], t["x_before"], t["action"]
    q = t["q"].astype(float); dq = q[:, 1] - q[:, 0]; h = np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)
    R = np.maximum(0, 10 * (F[:, 8, 5, 4] - th) - 10 * F[:, 7, 4, 3]); R[~ok] = 0
    new = dq - k * R
    N = len(x)
    for px in (594, 722, 898):
        print(f"pipe-stuck runs at x={px}:")
        i = 1
        while i < N:
            if x[i] == px and ep[i] == ep[i - 1] and x[i - 1] == px:
                j = i
                while j + 1 < N and ep[j + 1] == ep[i] and x[j + 1] == px: j += 1
                run = range(i - 1, j + 1)
                esc = None
                for m in run:
                    if m + 1 <= j and new[m] <= 0 and new[m + 1] > 0:
                        esc = m + 1 - (i - 1); break
                print(f"   ep{ep[i]:2d} recorded stuck {j - i + 2:3d} decisions -> with R: release+press after {esc} decisions;  R>0 in {np.mean(R[list(run)] > 0):.2f} of stuck decisions")
                i = j + 1
            i += 1
    for lo, hi, nm in [(560, 640, "pipe2 area"), (690, 770, "pipe3 area"), (860, 945, "pipe4 area")]:
        m = (x >= lo) & (x <= hi) & (h >= 4) & (h < 60)
        print(f"{nm}: in-air states n={m.sum()} R>0 in {np.mean(R[m] > 0):.3f}  (flip J->0 among them: {np.sum(m & (dq > 0) & (new <= 0))})")
    far = (x < 380) | (x > 960)
    print("elsewhere R>0:", np.sum(R[far] > 0), "of", far.sum())
