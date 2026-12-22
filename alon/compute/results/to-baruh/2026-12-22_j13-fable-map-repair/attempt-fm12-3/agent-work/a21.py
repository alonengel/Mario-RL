"""Evaluate candidate FALL / RISE banks on the real baseline states."""
import numpy as np
from common import *
from bank import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/c3_base.npz"); c3, rows, keepidx = z["c3"], z["rows"], z["keep"]
L = np.load("work/labels_base.npz"); fall, rise, sg, sa, ok = L["fall"], L["rise"], L["sg"], L["sa"], L["ok"]
d32 = rows[:, 3] - rows[:, 2]; d31 = rows[:, 3] - rows[:, 1]; d30 = rows[:, 3] - rows[:, 0]
classes = {"fall(d32>0)": ok & (d32 > 0), "fall(d32=0,d31>0)": ok & (d32 == 0) & (d31 > 0), "rise(d32<0)": ok & (d32 < 0), "rise(d32=0,d31<0)": ok & (d32 == 0) & (d31 < 0),
           "still-ground": sg, "still-air": sa}

FALL = {
 "F1: 61": [(61, 1, 0, 4)],
 "F2: 61+38": [(61, 1, 0, 4), (38, 1, 0, 4)],
 "F3: 63": [(63, 1, 0, 3)],
 "F4: 61+63": [(61, 1, 0, 4), (63, 1, 0, 3)],
 "F5: 61+63+41+20": [(61, 1, 0, 4), (63, 1, 0, 3), (41, 1, 0, 4), (20, 1, 0, 4)],
 "F6: 61+38+63+46+41+20+55": [(61, 1, 0, 4), (38, 1, 0, 4), (63, 1, 0, 3), (46, 1, 0, 3), (41, 1, 0, 4), (20, 1, 0, 4), (55, 1, 0, 4)],
}
RISE = {
 "R1: 42": [(42, 1, 0, 4)],
 "R2: 42+2": [(42, 1, 0, 4), (2, 1, 0, 4)],
 "R3: 27": [(27, 1, 0, 5)],
 "R4: 42+27": [(42, 1, 0, 4), (27, 1, 0, 5)],
 "R5: 42+2+27+58+15": [(42, 1, 0, 4), (2, 1, 0, 4), (27, 1, 0, 5), (58, 1, 0, 4), (15, 1, 0, 4)],
 "R6: 42+2+27+0+11": [(42, 1, 0, 4), (2, 1, 0, 4), (27, 1, 0, 5), (0, 1, 0, 4), (11, 1, 0, 4)],
}
for th in (0.5, 1.0):
    print(f"\n================ theta {th}")
    for name, terms in {**FALL, **RISE}.items():
        out = bank_units(c3, terms, th).sum(axis=(1, 2))
        report(name, out, classes)
