"""Timeline of the LD unit (pre-activation z - theta, i.e. h before the ReLU) and of the recorded / new argmax around
chosen call-001 (or call-000) episode ranges.  usage: python s20_timeline001.py CALL EP:FROM:TO [...]"""
import sys
import numpy as np
from ld_common import load, NAMES, HAS_A, HERE

U = np.load(HERE / "ld_unit.npz")
w7 = U["w7_row"].astype(np.float64)
b7 = float(U["b7"])
col = U["w9_col"].astype(np.float64)
nz = np.flatnonzero(w7)
call = int(sys.argv[1])
d = load(hidden=True, call=call)
pre = d["F"][:, nz].astype(np.float64) @ w7[nz] + b7
h = np.maximum(0, pre)
Q0 = d["Q"]
Q1 = Q0 + h[:, None] * col[None, :]
a0, a1 = Q0.argmax(1), Q1.argmax(1)
for spec in sys.argv[2:]:
    e, a, b = map(int, spec.split(":"))
    ii = np.flatnonzero((d["ep"] == e) & (d["pos"] >= a) & (d["pos"] <= b))
    print(f"\n== call {call:03d} ep {e} pos {a}-{b}")
    print("  pos    x   m  ph   feet  Qmax   pre(LD)  rec.action    old argmax -> new argmax   A-adv(old)")
    for i in ii:
        ph = "L" if d["land"][i] else ("F" if d["fg"][i] else "GUDA?"[d["ph"][i]])
        aa = a0[i]
        adv = Q0[i, aa] - Q0[i, {2: 1, 4: 3, 5: 0, 7: 6, 9: 8}[aa]] if HAS_A[aa] else float("nan")
        print(f"  {d['pos'][i]:3d} {d['x'][i]:4d} {d['m'][i]:3d}  {ph:2s} {d['feet'][i]:4.0f} {d['qmax'][i]:6.1f}  {pre[i]:7.2f}  "
              f"{NAMES[d['act'][i]]:6s}{'*' if d['rnd'][i] else ' '}  {NAMES[aa]:6s} -> {NAMES[a1[i]]:6s}{' CHG' if aa != a1[i] else '    '}  {adv:6.2f}")
