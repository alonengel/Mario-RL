"""Step 5 design: how small can the silent-state weights be and still decide the silent states?"""
import numpy as np

from conv import head
from make4 import build as build4
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
RAB = 4
w4 = build4()
variants = {
    "487 .06 | 457 .20 | 204 .15 | 185 .20": {487: 0.06, 457: 0.20, 204: 0.15, 185: 0.20},
    "487 .04 | 457 .20 | 204 .15 | 185 .20": {487: 0.04, 457: 0.20, 204: 0.15, 185: 0.20},
    "487 .04 | 457 .15 | 204 .10 | 185 .15": {487: 0.04, 457: 0.15, 204: 0.10, 185: 0.15},
    "487 .04 only": {487: 0.04},
    "457 .20 | 204 .15 | 185 .20 only": {457: 0.20, 204: 0.15, 185: 0.20},
}
for name, sil in variants.items():
    w5 = {k: v.copy() for k, v in w4.items()}
    for u, v in sil.items():
        w5["8.weight"][RAB, u] += np.float32(v)
    out = []
    for call in (0, 4):
        f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
        q4, _ = head(w4, f)
        q5, _ = head(w5, f)
        a4, a5 = q4.argmax(1), q5.argmax(1)
        non = (t["hidden"] > 0.05).sum(1)
        x = t["x_before"]
        h = t["hidden"]
        g = {"silent&487": (non <= 4) & (h[:, 487] > 0.05), "silent, col0": (non <= 4) & (h[:, 487] <= 0.05) & (L["col"] == 0), "silent other": (non <= 4) & (h[:, 487] <= 0.05) & (L["col"] != 0),
             "semi5-19": (non >= 5) & (non < 20), "pipe3 foot": (x >= 700) & (x <= 722) & (L["row"] == 10) & (non >= 5), "pipe4 foot": (x >= 880) & (x <= 900) & (L["row"] == 10) & (non >= 5), "awake": non >= 40}
        s = []
        for k, m in g.items():
            m = m & valid
            if m.sum():
                s.append(f"{k}: {'RAB %.2f' % np.mean(a5[m] == 4) if k.startswith('silent') else 'chg %.2f' % np.mean(a4[m] != a5[m])}")
        out.append(f"call {call}: " + ", ".join(s))
    print(name)
    for o in out:
        print("    " + o)
