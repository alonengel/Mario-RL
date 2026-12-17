"""Fresh A presses (A-action after a non-A action) by policy, in given x windows, calls 001 and 002: margin R+A+B-R+B,
outcome of the game, and activations of candidate units. python press_units.py"""
import numpy as np

from common import NAMES, load_trace

HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
UNITS = [15, 37, 230, 447, 20, 102, 132, 305, 429, 162, 427, 122, 432, 339, 313, 471]
WIN = {"pit1-pre (960-1030)": (960, 1030), "first goomba (230-262)": (230, 262), "pit2-pre (1290-1360)": (1290, 1360)}
for call in (1, 2):
    t, res = load_trace(call)
    ep, act, rnd, x, q = t["episode"], t["action"], t["random"], t["x_before"], t["q"]
    h = t["hidden"].astype(np.float32)
    maxx = {r["episode"]: r["max_x"] for r in res["episodes"]}
    print(f"=== call {call}")
    for name, (lo, hi) in WIN.items():
        print(f"  {name}: ep x act margin outcome | " + " ".join(f"u{u}" for u in UNITS))
        for r in np.flatnonzero((x >= lo) & (x <= hi) & ~rnd):
            if r == 0 or ep[r - 1] != ep[r] or not HAS_A[act[r]] or HAS_A[act[r - 1]]:
                continue
            m = q[r, 4] - q[r, 3]
            out = maxx[ep[r]]
            print(f"   e{ep[r]:2d} {x[r]:4d} {NAMES[act[r]]:6s} {m:5.2f} {out:5d} | " + " ".join(f"{h[r, u]:4.0f}" for u in UNITS))
