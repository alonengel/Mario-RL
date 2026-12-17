"""Unit activations at pipe bases by state: airborne, k-th ground decision since landing, settled, edge."""
import numpy as np
from syn_common import load, NAMES, HAS_A

d = load()
rows, h, q = d["rows"], d["h"], d["q"]
ep, x, ph, sub = d["ep"][rows], d["x"][rows], d["phase"][rows], d["sub"][rows]
qmax = q.max(1)
PIPES = np.array([594, 722, 898])
dist = np.abs(x[:, None] - PIPES[None]).min(1)
pipe_id = np.abs(x[:, None] - PIPES[None]).argmin(1)
atbase = (dist <= 6)
# ground run index: number of consecutive GROUND labels before this row within the episode (0 = first ground row)
gk = np.full(len(rows), -1)
for i in range(len(rows)):
    if ph[i] == 0:
        if i > 0 and ep[i - 1] == ep[i] and ph[i - 1] == 0 and gk[i - 1] >= 0:
            gk[i] = gk[i - 1] + 1
        else:
            gk[i] = 0
UNITS = [463, 335, 349, 367, 322, 432, 379, 137, 244, 129, 148, 446, 382, 329, 486, 93]
W9 = d["w"]["9.weight"].astype(np.float64)
cats = {}
lowish = qmax <= 20
cats["base air DOWN"] = atbase & lowish & (ph == 2)
cats["base air UP"] = atbase & lowish & (ph == 1)
cats["base G k=0"] = atbase & lowish & (gk == 0)
cats["base G k=1"] = atbase & lowish & (gk == 1)
cats["base G k=2"] = atbase & lowish & (gk == 2)
cats["base G k>=3"] = atbase & lowish & (gk >= 3)
cats["edge (sub)"] = sub == "edge"
cats["retreat-move"] = sub == "retreat-move"
cats["HIGH (Qmax>50)"] = qmax > 50
cats["HIGH UP"] = (qmax > 50) & (ph == 1)
cats["HIGH G"] = (qmax > 50) & (ph == 0)
print("cat".ljust(16), "n".rjust(5), " ".join(f"u{u}".rjust(6) for u in UNITS), "  RAB-RB  RAB-max  RB-max")
for k, s in cats.items():
    if s.sum() == 0:
        continue
    mu = h[s][:, UNITS].mean(0)
    rabrb = (q[s, 4] - q[s, 3]).mean()
    rabmax = (q[s, 4] - qmax[s]).mean()
    rbmax = (q[s, 3] - qmax[s]).mean()
    print(k.ljust(16), str(int(s.sum())).rjust(5), " ".join(f"{m:6.1f}" for m in mu), f"  {rabrb:6.2f}  {rabmax:6.2f}  {rbmax:6.2f}")
# per pipe split of settled vs edge for the key gating units
print()
for p, name in enumerate(["p2", "p3", "p4"]):
    for k in ("base air DOWN", "base G k=0", "base G k=1", "base G k>=3"):
        s = cats[k] & (pipe_id == p)
        if s.sum():
            print(name, k.ljust(14), int(s.sum()), " ".join(f"u{u}={h[s][:, u].mean():5.1f}" for u in (463, 335, 367, 349, 137, 244, 446)))
# edge split by loop location
for lo, hi, name in ((600, 640, "edge x611 (pipe-2 top)"), (800, 830, "edge x812")):
    s = cats["edge (sub)"] & (x >= lo) & (x <= hi)
    print(name, int(s.sum()), " ".join(f"u{u}={h[s][:, u].mean():5.1f}" for u in (463, 335, 367, 349, 137, 244, 446)))
