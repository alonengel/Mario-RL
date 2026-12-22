"""Pit-near units 462 and 263: where do they fire, and what would a +k weight to R+A / R+A+B change?  (step-5 trace, call 7,
plus step-4 trace call 6: recorded hidden activations and Q values of those networks)"""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
J = [2, 4, 5, 7, 9]
for call in (7,):
    t, r = load_trace(call); d = describe_all(t)
    H = t["hidden"]; Q = t["q"]; x = t["x_before"]
    keep = (t["step"] < 450) & (d["mr"] >= 0)
    gr = d["ground"]
    act = H[:, 462] + H[:, 263]
    print(f"call {call}: units 462+263 active (>2) in {np.mean(act[keep] > 2):.3f} of states")
    zones = [("x<900", x < 900), ("pit1 zone 900-1140", (x >= 900) & (x < 1140)), ("pit2 zone 1180-1430", (x >= 1180) & (x < 1430)), ("1430-2280", (x >= 1430) & (x < 2280)),
             ("stairs-2 zone 2280-2500", (x >= 2280) & (x < 2500)), ("x>=2500", x >= 2500)]
    for zn, zm in zones:
        m = keep & zm & (act > 2)
        print(f"   {zn:26s}: active states {int(m.sum()):4d} (ground {int((m & gr).sum())}, air {int((m & ~gr).sum())}) mean sum {act[m].mean() if m.sum() else 0:.1f}")
    for k in (0.0, 0.2, 0.3, 0.4):
        q = Q.copy(); q[:, [2, 4]] += (k * act)[:, None]
        g = q.argmax(1)
        line = []
        for dx in (1, 2, 3, 4):
            m = keep & gr & (d["mr"] == 10) & (d["pit_dx"] == dx)
            line.append(f"pit dx{dx}: {np.isin(g[m], J).mean():.2f} (n{int(m.sum())})")
        m = keep & gr & (d["mr"] == 10) & (d["pit_dx"] > 6)
        ma = keep & ~gr & (d["dr"] > 0)
        print(f"   k={k}: P(A) on ground " + ", ".join(line) + f", no pit: {np.isin(g[m], J).mean():.3f} | falling: {np.isin(g[ma], J).mean():.3f} | changed greedy action in {np.mean(g[keep] != Q[keep].argmax(1)):.4f}")
    # where the greedy action changes for k=0.3, outside the pit-edge states
    q = Q.copy(); q[:, [2, 4]] += (0.3 * act)[:, None]; g = q.argmax(1)
    ch = keep & (g != Q.argmax(1))
    print("   changed states by zone (k=0.3):", {zn: int((ch & zm).sum()) for zn, zm in zones}, "| of them on ground:", int((ch & gr).sum()), "in air:", int((ch & ~gr).sum()))
    print("   changed states, Mario row hist:", np.bincount(d["mr"][ch], minlength=13))
