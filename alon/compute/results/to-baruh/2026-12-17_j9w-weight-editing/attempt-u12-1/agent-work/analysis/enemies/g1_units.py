"""Which hidden units separate 'airborne (descending) at the G1 take-off zone' from 'on the ground there'?
Also: units that drive the A preference in the failing descents. Statistics only.
Usage: python work/analysis/enemies/g1_units.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, NAMES  # noqa: E402

np.set_printoptions(precision=2, suppress=True, linewidth=220)
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
w = base()
W9 = w["9.weight"].astype(np.float64)
H = tr["hidden"].astype(np.float32)
xb = tr["x_before"]
zone = (xb >= 232) & (xb <= 260)
air = zone & z["airborne"] & (z["mario_row_bottom"] < 70)
gnd = zone & z["on_ground"]
print("zone rows: air", air.sum(), "ground", gnd.sum())
for i in np.flatnonzero(air | gnd):
    pass
d = (H[air].mean(0) - H[gnd].mean(0)) / np.sqrt(0.5 * (H[air].var(0) + H[gnd].var(0)) + 1e-6)
pairs = [(4, 3), (2, 1), (5, 0), (7, 6), (9, 8)]
Apush = np.stack([W9[a] - W9[b] for a, b in pairs])
print("units most active in the AIR (vs ground) in the zone:")
for u in np.argsort(-d)[:10]:
    print(f" unit {u:3d} d' {d[u]:+.2f} air {H[air,u].mean():6.2f} gnd {H[gnd,u].mean():6.2f} | A-push (RAB-RB, RA-R, A-noop, LA-L, LAB-LB) {Apush[:,u]}")
print("units most active on the GROUND (vs air) in the zone:")
for u in np.argsort(d)[:10]:
    print(f" unit {u:3d} d' {d[u]:+.2f} air {H[air,u].mean():6.2f} gnd {H[gnd,u].mean():6.2f} | A-push {Apush[:,u]}")
# contributions to Q[R+A+B]-Q[R+B] and Q[R+A]-Q[R+B] (the two A choices seen in failing descents) in air rows of the zone
fail_eps = [0, 8, 11, 16, 27]
fa = air & np.isin(tr["episode"], fail_eps)
pa = air & ~np.isin(tr["episode"], fail_eps + [7, 29])
for name, m in (("failing-episode descents", fa), ("passing-episode air rows", pa)):
    c = H[m].mean(0) * (W9[4] - W9[3])
    print(f"{name}: n {m.sum()} mean Q[R+A+B]-Q[R+B] = {(H[m] @ (W9[4]-W9[3]) + w['9.bias'][4]-w['9.bias'][3]).mean():.2f}; top unit contributions:",
          [(int(u), round(float(c[u]), 2)) for u in np.argsort(-np.abs(c))[:10]])
    print("   rows:", [(int(tr['episode'][i]), int(tr['step'][i]), int(xb[i]), int(z['mario_row_bottom'][i]), round(float(z['a_pref'][i]), 2)) for i in np.flatnonzero(m)][:30])
