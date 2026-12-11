"""All on-ground takeoffs (prev action 0, action J by the network) that the pipe-far unit P would veto, with context."""
import json
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
call = 2
t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz")); gp = dict(np.load(ROOT / "work" / f"goomba_{call:03d}.npz"))
res = json.loads((ROOT / "log" / "calls" / f"{call:03d}" / "result.json").read_text()); end = {r["episode"]: r["max_x"] for r in res["episodes"]}
F = f["feat"].reshape(-1, 64, 7, 7); ok = f["ok"]; ep, x, a, r = t["episode"], t["x_before"], t["action"], t["random"]
q = t["q"].astype(float); dq = q[:, 1] - q[:, 0]
h = np.where(p["bottom"] >= 0, 72 - p["bottom"], 99); gd = np.where(gp["gcol"] >= 0, (gp["gcol"] - 44) / 0.328, 999)
P = np.maximum(0, F[:, 9, 5, 6] + F[:, 7, 5, 6] + F[:, 63, 6, 5] - 0.15); P[~ok] = 0
pipes = [448, 608, 736, 912, 2608, 2864]
n = 0
for i in range(1, len(x)):
    if ep[i] != ep[i - 1] or a[i - 1] != 0 or a[i] != 1 or r[i]: continue
    if dq[i] - 3 * P[i] > 0: continue
    dpp = min([pp - 16 - x[i] for pp in pipes if pp - 16 - x[i] >= -2] or [9999])
    n += 1
    print(f"  ep{ep[i]:2d} x{x[i]:5d} h{h[i]:3d} d_pipe {dpp:4d} goomba {gd[i]:4.0f} dq {dq[i]:+.2f} P {P[i]:.2f}  (episode ended at {end[ep[i]]})")
print("total vetoed takeoffs:", n)
