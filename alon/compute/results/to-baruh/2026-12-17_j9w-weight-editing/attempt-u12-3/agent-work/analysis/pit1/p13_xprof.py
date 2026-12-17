"""Where along the level do candidate units fire? Mean activation and firing rate per 50-px x bin, HIGH+MID rows
(Qmax > 5 under the call-001 network), both calls pooled (call 0 ep 9 dropped)."""
import numpy as np

from p5_groups import D
from pitcommon2 import H

U = [37, 370, 432, 322, 382, 349, 397, 463, 335, 137]
hs, xs, qm = [], [], []
for call in (1, 0):
    Hc = H(call)
    d = D(call)
    keep = np.ones(len(Hc["rows"]), bool)
    if call == 0:
        keep &= d["ep"][Hc["rows"]] != 9
    hs.append(Hc["h"][keep])
    xs.append(d["x"][Hc["rows"][keep]])
    qm.append(Hc["q"][keep].max(1))
h, x, qmax = np.concatenate(hs), np.concatenate(xs), np.concatenate(qm)
m = qmax > 5
print("x bin     n   | " + " ".join(f"   u{u:<4d}" for u in U) + "   (mean / % on)")
for b in range(0, 1800, 50):
    s = m & (x >= b) & (x < b + 50)
    if s.sum() < 5:
        continue
    print(f"{b:4d}-{b + 50:<4d} {s.sum():5d} | " + " ".join(f"{h[s, u].mean():4.1f}/{(h[s, u] > 0).mean() * 100:3.0f}" for u in U))
