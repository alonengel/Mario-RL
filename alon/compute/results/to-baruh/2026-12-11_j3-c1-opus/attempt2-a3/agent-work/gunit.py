"""Candidate 'Goomba close' unit G = ReLU(ch13(r6,c5) + ch45(r5,c6) - th): where it fires and what the network did."""
import json, sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
th = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
for call in (0, 1):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
    p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz")); gp = dict(np.load(ROOT / "work" / f"goomba_{call:03d}.npz"))
    res = json.loads((ROOT / "log" / "calls" / f"{call:03d}" / "result.json").read_text())
    F = f["feat"].reshape(-1, 64, 7, 7); ok = f["ok"]; x = t["x_before"]; ep = t["episode"]; a = t["action"]; r = t["random"]
    q = t["q"].astype(float); dq = q[:, 1] - q[:, 0]
    h = np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)
    gd = np.where(gp["gcol"] >= 0, (gp["gcol"] - 44) / 0.328, 999)
    G = np.maximum(0, F[:, 13, 6, 5] + F[:, 45, 5, 6] - th); G[~ok] = 0
    fire = np.flatnonzero(G > 0)
    print(f"call {call}: G>0 in {len(fire)} states; goomba-distance of those: median {np.median(gd[fire]):.0f}, "
          f"share with a goomba 5-45 px: {np.mean((gd[fire] > 5) & (gd[fire] < 45)):.2f}")
    endx = {e["episode"]: (e["max_x"], e["end"]) for e in res["episodes"]}
    for i in fire:
        prev = a[i - 1] if ep[i - 1] == ep[i] else -1
        if a[i] == 0 and h[i] <= 3 and prev == 0:
            died_soon = endx[ep[i]][1] == "died" and endx[ep[i]][0] - x[i] < 40
            print(f"   ep{ep[i]:2d} x{x[i]:5d} g{gd[i]:4.0f} G{G[i]:.2f} dq{dq[i]:+.2f}{' random' if r[i] else ''} -> episode ended at {endx[ep[i]][0]} ({endx[ep[i]][1]}){'  <== died within 40px' if died_soon else ''}")
