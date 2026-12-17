import numpy as np, sys
sys.path.insert(0, "work")
from common import *

LEFT = [6, 7, 8, 9]
for call in ("000", "001", "002"):
    t, r = load_trace(call)
    ep, x, a, rnd, q = t["episode"], t["x_before"], t["action"], t["random"], t["q"]
    for lo, hi, gate in ((1040, 1125, 1140), (1330, 1420, 1440)):
        for e in range(30):
            idx = np.flatnonzero((ep == e) & (x >= lo) & (x < hi))
            if len(idx) == 0:
                continue
            passed = r["episodes"][e]["max_x"] >= gate
            seq = " ".join(f"{x[i]}:{NAMES[a[i]]}{'*' if rnd[i] else ''}" for i in idx)
            nleft = int(np.isin(a[idx][~rnd[idx]], LEFT).sum())
            print(f"{call} pit@{gate} ep{e:2d} {'pass' if passed else 'DIED'} left={nleft}: {seq}")
