"""What drives the A press in the gap: change of unit contributions to D = Q[R+A+B] - Q[noop] between the release
decision and the following press decision (current network), for wasted presses (in the air) and real take-offs.
python trigger.py"""
import numpy as np

from common import ME, NETS, SHORT, load_call, load_net, pre

w = load_net(NETS[2])
W9 = w["9.weight"]
coef = W9[4] - W9[0]
pairs = {  # (call, ep, release step, press step, label)
    "wasted": [(2, 17, 91, 92), (2, 21, 151, 152), (2, 24, 79, 80), (2, 12, 146, 147), (2, 16, 92, 93)],
    "takeoff": [(2, 9, 78, 79), (2, 10, 130, 131), (2, 20, 97, 98), (2, 1, 76, 77), (2, 13, 73, 74), (2, 8, 82, 83)],
}
D = {c: load_call(c) for c in (2,)}
tr = np.load(ME / "track002.npz")
res = {}
for lab, lst in pairs.items():
    deltas = []
    for c, e, s0, s1 in lst:
        d = D[c]
        i0 = np.flatnonzero((d["episode"] == e) & (d["step"] == s0))[0]
        i1 = np.flatnonzero((d["episode"] == e) & (d["step"] == s1))[0]
        h0 = np.maximum(pre(w, d["feat"][i0:i0 + 1])[0], 0)
        h1 = np.maximum(pre(w, d["feat"][i1:i1 + 1])[0], 0)
        D0 = h0 @ coef + w["9.bias"][4] - w["9.bias"][0]
        D1 = h1 @ coef + w["9.bias"][4] - w["9.bias"][0]
        print(f"{lab:7s} ep{e:2d}: s{s0} x{d['x_before'][i0]} h{tr['height'][i0]:5.1f} {SHORT[d['action'][i0]]:4s} D={D0:+6.2f}"
              f"  ->  s{s1} x{d['x_before'][i1]} h{tr['height'][i1]:5.1f} {SHORT[d['action'][i1]]:4s} D={D1:+6.2f}")
        deltas.append((h1 - h0) * coef)
    res[lab] = np.mean(deltas, 0)
for lab, dv in res.items():
    o = np.argsort(dv)
    print(f"\n{lab}: mean change of D = {dv.sum():+.2f}; largest positive contributions (unit: delta):")
    print("   " + ", ".join(f"{u}:{dv[u]:+.2f}" for u in o[::-1][:10]))
    print("   largest negative: " + ", ".join(f"{u}:{dv[u]:+.2f}" for u in o[:6]))
