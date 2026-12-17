"""Jump physics from the recorded data (both calls): flight length vs A-hold length and run-up speed.

Take-off t0: the action holds A, the previous action did not, the feet row is at ground level (70..74) and the feet
row rises in the next 2 pictures. Hold = consecutive A-holding decisions from t0 (counting t0).
Landing: the first later decision whose feet row is back at ground level (>= 70) after having been <= 66.
Flight = t_land - t0 decisions; distance = x(t_land) - x(t0). Only flights that end at ground level within 20 decisions
and with no Left action in the air (so that the horizontal speed is kept) are used for the main table.
Also reports, per hold, the minimum distance that guarantees clearing each pit from a take-off at d px before
the last standing x: a jump from x0 clears pit 1 if x0 + distance >= 1124 (small Mario's right foot probe x+12
reaches the far ground at 1136) and pit 2 if x0 + distance >= 1412.
Writes jumps_all.npz. Usage: python jump_table.py"""
import numpy as np
from pitlib import load, HOLDS_A, HOLDS_L, HERE, SHORT

recs = []
for call in (0, 1):
    res, tr, z = load(call)
    ep, st, xb, act = tr["episode"], tr["step"], tr["x_before"], tr["action"]
    rb = z["mario_row_bottom"]
    n = len(ep)
    for t0 in range(1, n - 3):
        if ep[t0 - 1] != ep[t0] or st[t0 - 1] != st[t0] - 1:
            continue
        if not (HOLDS_A[act[t0]] and not HOLDS_A[act[t0 - 1]]):
            continue
        if not (70 <= rb[t0] <= 74):
            continue
        if not (ep[t0 + 2] == ep[t0] and rb[t0 + 1] >= 0 and rb[t0 + 2] >= 0 and rb[t0 + 2] < rb[t0] - 3):
            continue
        hold = 0
        t = t0
        while t < n and ep[t] == ep[t0] and HOLDS_A[act[t]]:
            hold += 1
            t += 1
        # landing
        high = False
        land = -1
        apex = 99
        anyL = False
        anyrand = False
        for t in range(t0 + 1, min(n, t0 + 25)):
            if ep[t] != ep[t0] or st[t] != st[t0] + (t - t0):
                break
            if rb[t] >= 0:
                apex = min(apex, rb[t])
                if rb[t] <= 66:
                    high = True
                if high and rb[t] >= 70:
                    land = t
                    break
            if HOLDS_L[act[t - 1]] and t - 1 > t0:
                anyL = True
            if tr["random"][t - 1] and t - 1 > t0:
                anyrand = True
        vx0 = xb[t0] - xb[t0 - 1]
        recs.append((call, ep[t0], st[t0], xb[t0], vx0, hold, apex, land >= 0,
                     (st[land] - st[t0]) if land >= 0 else -1, (xb[land] - xb[t0]) if land >= 0 else -1,
                     anyL, anyrand, rb[t0]))
names = ["call", "ep", "step", "x0", "vx0", "hold", "apex", "landed", "flight", "dist", "anyL", "anyrand", "row0"]
R = {k: np.array([r[i] for r in recs]) for i, k in enumerate(names)}
np.savez(HERE / "jumps_all.npz", **R)
print("take-offs found:", len(recs))
ok = R["landed"] & ~R["anyL"] & (R["vx0"] >= 10)
print("\nfast run-up (vx0 >= 10 px/decision), no Left in the air, landed at ground level:")
print("hold   n  flight(dec) median [min,max]  distance(px) median [min,max]  apex row median [min,max]")
for h in range(1, 12):
    m = ok & (R["hold"] == h)
    if m.sum():
        print(f"{h:4d} {m.sum():3d}   {np.median(R['flight'][m]):5.1f} [{R['flight'][m].min():2d},{R['flight'][m].max():2d}]"
              f"          {np.median(R['dist'][m]):6.1f} [{R['dist'][m].min():4d},{R['dist'][m].max():4d}]"
              f"        {np.median(R['apex'][m]):5.1f} [{R['apex'][m].min():2d},{R['apex'][m].max():2d}]")
m = ok & (R["hold"] >= 12)
if m.sum():
    print(f" >=12 {m.sum():3d}   {np.median(R['flight'][m]):5.1f}  dist {np.median(R['dist'][m]):6.1f}")
ok2 = R["landed"] & ~R["anyL"] & (R["vx0"] >= 5) & (R["vx0"] < 10)
print("\nslower run-up (5 <= vx0 < 10):")
for h in range(1, 12):
    m = ok2 & (R["hold"] == h)
    if m.sum():
        print(f"{h:4d} {m.sum():3d}   flight {np.median(R['flight'][m]):5.1f} [{R['flight'][m].min():2d},{R['flight'][m].max():2d}]"
              f"  dist {np.median(R['dist'][m]):6.1f} [{R['dist'][m].min():4d},{R['dist'][m].max():4d}]  apex {np.median(R['apex'][m]):5.1f}")
print("\nper-hold time to come back down to ground level, fast run-up: the decision index (after take-off) at which the"
      " feet row first exceeds 69 again = flight; horizontal = flight * ~12 px")
