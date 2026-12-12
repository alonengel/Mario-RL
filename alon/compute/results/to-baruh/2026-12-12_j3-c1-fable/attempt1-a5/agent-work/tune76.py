"""Hand check of one design choice for unit 76: the weight on ch60[5,0] (and optionally ch22[5,0]).
For a few episodes of call 002 print native dq and the candidate dq for several weights.
python work/tune76.py w60a,w22a w60b,w22b ..."""
import sys
import numpy as np
sys.path.insert(0, "work")
from build import set_unit, copy
from shift_lib import dq_of

pairs = [tuple(float(v) for v in s.split(",")) for s in sys.argv[1:]]
base = dict(np.load("log/steps/02/network.npz"))
t = np.load("log/calls/002/trace.npz")
Fz = np.load("work/feat_002.npz")
P = np.load("work/pos_002.npz")
ep, xb, q, act, rnd = t["episode"], t["x_before"], t["q"], t["action"], t["random"]
d0 = q[:, 1] - q[:, 0]
nets = []
for (a, b) in pairs:
    w = copy(base)
    set_unit(w, 76, {(60, 5, 1): 1.0, (22, 5, 1): 1.0, (22, 5, 2): 1.0, (60, 5, 0): a, (22, 5, 0): b,
                     (36, 4, 5): -2.0, (36, 4, 6): -2.0}, 0.0, -2.0)
    nets.append(w)
for e, (x0, x1) in ((3, (658, 721)), (5, (659, 722)), (15, (655, 720)), (8, (661, 686)), (13, (661, 690)), (23, (659, 694)), (18, (651, 700)), (9, (655, 720))):
    idx = np.flatnonzero((ep == e) & (xb >= x0) & (xb <= x1))
    f = Fz["feat"][idx].astype(np.float32)
    res = [dq_of(w, f)[0] for w in nets]
    print(f"--- ep {e}")
    print("    x  row  a  native | " + " ".join(f"{a:g},{b:g}".rjust(8) for a, b in pairs))
    for j, i in enumerate(idx):
        print(f"{xb[i]:5d} {P['row'][i]:3d}  {act[i]}{'R' if rnd[i] else ' '} {d0[i]:6.2f} | " + " ".join(f"{r[j]:8.2f}" for r in res))
