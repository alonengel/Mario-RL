"""Step-1/2 units in call 4 (played by try3) and in call 2 (played by try2): active rows and decided rows by zone, to
check that step 3 did not disturb them. Units: C1 = unit 0 (R+A+B 0.35), T1 = unit 7 (R+A 0.35), T2 = unit 1 (R+B 0.5),
T3 = unit 2 (Left -1.0), T4 = unit 10 (R+B, whole column), E1 = 0.20 x h367 on R+A.
Decided = removing the unit's whole contribution (column of 9.weight) changes the try3 greedy action (non-random rows).
Usage: python work/analysis/critic2/k18_copies_c4.py"""
import numpy as np

from k00_lib import load, nets, ZNAMES, HA, HL

W3 = nets(["try3"])["try3"]["9.weight"].astype(np.float64)
UNITS = {"C1 u0": 0, "T1 u7": 7, "T2 u1": 1, "T3 u2": 2, "T4 u10": 10, "E1 u367": 367}
for call in (2, 4):
    d = load(call)
    h = np.maximum(d["pre3"].astype(np.float64), 0)
    q = d["Q_try3"].astype(np.float64) if call == 4 else d["Q_try2"].astype(np.float64)
    g = q.argmax(1)
    nr = ~d["random"]
    print(f"\n===== call {call} ({'try3' if call == 4 else 'try2'})")
    for name, u in UNITS.items():
        if u == 367:
            t = np.zeros_like(q)
            t[:, 2] = 0.20 * h[:, 367]
        else:
            col = W3[:, u].copy()
            if u == 10 and call == 2:
                col[3] = 2.0
            t = h[:, [u]] * col[None, :]
        g0 = (q - t).argmax(1)
        dec = (g0 != g) & nr
        act = h[:, u] > 0
        zc = {}
        for i in np.flatnonzero(dec):
            zc[ZNAMES[d["zone"][i]]] = zc.get(ZNAMES[d["zone"][i]], 0) + 1
        fl = {"A added": int((dec & HA[g] & ~HA[g0]).sum()), "A removed": int((dec & ~HA[g] & HA[g0]).sum()),
              "Left removed": int((dec & ~HL[g] & HL[g0]).sum()), "Left added": int((dec & HL[g] & ~HL[g0]).sum())}
        print(f"   {name:8s}: active {act.sum():4d} rows ({act.mean() * 100:4.1f}%), decides {dec.sum():3d} {fl} by zone {zc}")
