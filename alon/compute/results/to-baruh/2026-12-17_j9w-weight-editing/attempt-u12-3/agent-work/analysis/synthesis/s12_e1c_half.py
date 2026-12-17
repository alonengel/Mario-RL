"""E1c at half strength (W9[4,349] += 0.526, W9[4,367] += 0.363): LOW decisiveness vs MID/HIGH leak."""
import numpy as np
import evalx as E

W9 = E.W9b
dw = np.zeros_like(W9)
dw[4, 349] = 0.5 * (W9[:, 349].mean() - W9[4, 349])
dw[4, 367] = 0.5 * (W9[:, 367].mean() - W9[4, 367])
print("deltas", dw[4, 349], dw[4, 367])
Qh = E.new_q(dw)
A1 = E.report("E1c-half", Qh, show_high=40)
# LOW rows that still do not choose R+A+B: where are they
s = E.low & (A1 != 4)
print("LOW rows not R+A+B:", int(s.sum()), " by sub:", {k: int((s & v).sum()) for k, v in E.CATS.items() if (s & v).sum()})
