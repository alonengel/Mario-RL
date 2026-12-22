"""Valley check for the unit-337 veto: A-rate on the rising decisions in the valley, and unit 337 there."""
import numpy as np

from conv import head
from make5 import build as build5
from make6 import build as build6
from phases import setup

A = [2, 4, 5, 7, 9]
for v in (0.0, 0.4, 0.6, 1.0):
    w = build6(v)
    num = np.zeros(5)
    den = np.zeros(5)
    for call in (2, 4, 5):
        f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
        q, h = head(w, f)
        x = t["x_before"]
        isA = np.isin(q.argmax(1), A)
        for k in range(5):
            m = valid & (x >= 2200) & (x <= 2235) & (rk == k)
            num[k] += isA[m].sum()
            den[k] += m.sum()
    print(f"veto {v}: valley rising A-rate " + " ".join(f"#{k} {num[k] / max(den[k], 1):.2f}({int(den[k])})" for k in range(5)))
f, valid, L, since, rk, stand, prel, prel2, t = setup(5)
x = t["x_before"]
m = valid & (x >= 2200) & (x <= 2235) & (rk >= 0)
h = t["hidden"]
print("unit 337 on the valley's rising states (call 5): on-rate %.2f, activation percentiles [50, 75, 90, 99]" % np.mean(h[m, 337] > 0.5), np.percentile(h[m, 337], [50, 75, 90, 99]))
eps = sorted(set(t["episode"][valid & (x >= 2200) & (x <= 2230) & (L["row"] == 10)]))
for e in eps:
    mm = (t["episode"] == e) & (x >= 2196) & (x <= 2235)
    print(f"   call 5 ep {e}: decisions in the valley area {mm.sum()}")
