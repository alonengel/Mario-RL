"""Game mechanics from the recorded data (both calls): how each action changes horizontal speed in the air and on
the ground. dx(t) = x_after - x_before of decision t; we compare dx(t) with dx(t-1) for airborne decisions
(feet row well above the ground: row <= 66, and the next row also airborne) grouped by the R/L content of the action.
Usage: python air_physics.py"""
import numpy as np
from pitlib import load, SHORT, HOLDS_R, HOLDS_L, HOLDS_A, HOLDS_B

rows_all = []
for call in (0, 1):
    res, tr, z = load(call)
    act = tr["action"]
    dx = z["dx"]
    dxp = z["dx_prev"]
    rb = z["mario_row_bottom"]
    found = z["found"].astype(bool)
    qmax = z["qmax"]
    # airborne and clearly above the ground (feet row <= 66 means >= ~5 rows above the ground row 71-73)
    air = found & (rb >= 0) & (rb <= 66) & ~z["on_ground"].astype(bool) & np.isfinite(dx) & np.isfinite(dxp)
    air &= qmax > 5           # playing mode (not stuck at the screen edge)
    air &= z["mario_screen_x"] > 10
    rows_all.append((call, act[air], dx[air], dxp[air]))
act = np.concatenate([r[1] for r in rows_all])
dx = np.concatenate([r[2] for r in rows_all])
dxp = np.concatenate([r[3] for r in rows_all])
d = dx - dxp
print("airborne decisions (feet row <= 66), change of dx (px per decision) relative to the previous decision")
print("group                     n   mean ddx   frac ddx<0  frac ddx>0   (only rows with dx_prev >= 8: n, mean ddx)")
groups = {"R held (1-4)": HOLDS_R[act], "no direction (0,5,10,11)": ~HOLDS_R[act] & ~HOLDS_L[act],
          "  noop (0)": act == 0, "  A only (5)": act == 5, "  down/up (10,11)": (act == 10) | (act == 11),
          "L held (6-9)": HOLDS_L[act]}
for g, m in groups.items():
    fast = m & (dxp >= 8)
    print(f"{g:24s} {m.sum():5d} {d[m].mean():+8.2f} {np.mean(d[m] < 0):10.2f} {np.mean(d[m] > 0):10.2f}   "
          f"{fast.sum():5d} {d[fast].mean():+6.2f}")
print("\nper action (airborne, dx_prev >= 8):")
for a in range(12):
    m = (act == a) & (dxp >= 8)
    if m.sum():
        print(f"  {SHORT[a]:4s} n {m.sum():4d}  mean ddx {d[m].mean():+6.2f}  mean dx {dx[m].mean():5.2f}")
# two consecutive L decisions in the air
print("\nground (on_ground, playing) per action, dx_prev >= 8:")
for call in (0, 1):
    res, tr, z = load(call)
    a = tr["action"]
    g = z["on_ground"].astype(bool) & np.isfinite(z["dx"]) & np.isfinite(z["dx_prev"]) & (z["qmax"] > 5) & (z["dx_prev"] >= 8)
    for aa in (0, 1, 3, 4, 5, 6, 10, 11):
        m = g & (a == aa)
        if m.sum():
            print(f"  call {call} {SHORT[aa]:4s} n {m.sum():4d} mean ddx {(z['dx'][m]-z['dx_prev'][m]).mean():+6.2f}")
