"""Where is a unit high? For unit U: (1) its pre on every TK row; (2) the top-N protected rows (TOFF / K13) with zone,
state, try4 greedy, a_pref, RB_need; (3) the top-N rows overall outside the Koopa zone; (4) zone summary (q50/q99/max).
Usage: python work/analysis/koopa/ko07_unit_rows.py U [N] > work/analysis/koopa/out_ko07_uU.txt
"""
import sys
import numpy as np
from kolib import HERE, short, zone_of, ZONES

u = int(sys.argv[1])
N = int(sys.argv[2]) if len(sys.argv) > 2 else 25
S = dict(np.load(HERE / "sets.npz"))
v = S["pre"][:, u].astype(np.float64)


def line(p):
    st = "G" if S["ground"][p] else ("^" if S["asc"][p] else ("v" if S["desc"][p] else "-"))
    return (f"c{S['call'][p]} e{S['ep'][p]:2d} s{S['step'][p]:4d} x{S['x'][p]:5d} {zone_of(S['x'][p]):7s} ft{S['feet'][p]:3d} "
            f"{st}{'CJ' if S['can_jump'][p] else '  '} Ah{S['ah'][p]:+d} k{S['k'][p]:+d} g4 {short(S['g4'][p]):>3s} "
            f"ap4 {S['ap4'][p]:+6.2f} rbn4 {S['rbn4'][p]:6.2f} dK {S['dK'][p]:+5.0f} dG1 {S['dG1'][p]:+5.0f}  pre{u} {v[p]:+6.2f}")


print(f"=== unit {u}: TK rows (Koopa F2 rows)")
for p in np.flatnonzero(S["TK"]):
    print("  " + line(p))
for name in ("TOFF", "K13"):
    m = np.flatnonzero(S[name])
    o = m[np.argsort(-v[m])][:N]
    print(f"=== unit {u}: top {N} {name} rows (of {len(m)})")
    for p in o:
        print("  " + line(p))
m = np.flatnonzero(~((S["x"] >= 1540) & (S["x"] < 1700)))
o = m[np.argsort(-v[m])][:N]
print(f"=== unit {u}: top {N} rows outside x 1540-1700 (any state)")
for p in o:
    print("  " + line(p))
print(f"=== unit {u}: zone summary (all valid rows, calls 0-5): n, q50, q99, max, rows > 12 / > 16")
for n, a, b in ZONES:
    m = (S["x"] >= a) & (S["x"] < b)
    if m.sum() == 0:
        continue
    vv = v[m]
    print(f"  {n:7s} n {m.sum():6d} q50 {np.median(vv):+6.1f} q99 {np.quantile(vv, 0.99):+6.1f} max {vv.max():+6.1f} "
          f"> 12: {(vv > 12).sum():4d}  > 16: {(vv > 16).sum():4d}")
