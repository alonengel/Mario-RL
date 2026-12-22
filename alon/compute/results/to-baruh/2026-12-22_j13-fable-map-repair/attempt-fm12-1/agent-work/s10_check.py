import sys; sys.path.insert(0,"work")
from s9_check import *
spec = {37: 0.2, 415: 0.3, 178: 0.05}
t, L, q0, q1, cls = check("004", spec)
x = t["x_before"]; ep = t["episode"]
for e, lo, hi, row in ((0,1770,1778,9),(9,1770,1778,9),(20,276,284,9),(29,268,274,9)):
    for i in np.flatnonzero((ep==e)&(x>=lo)&(x<=hi)&(L["mr"]==row)):
        print(f"   target ep{e} x={x[i]} mA old {q0[i,A].max()-q0[i,NA].max():+.2f} new {q1[i,A].max()-q1[i,NA].max():+.2f} -> {ACT[int(q1[i].argmax())]}")
for e, lo, hi in ((0,1780,1790),(9,1780,1790),(1,1780,1790),(4,1780,1790),(2,272,284),(9,276,284),(10,276,284)):
    for i in np.flatnonzero((ep==e)&(x>=lo)&(x<=hi)&(L["mr"]==10)):
        print(f"   landing ep{e} x={x[i]} mA old {q0[i,A].max()-q0[i,NA].max():+.2f} new {q1[i,A].max()-q1[i,NA].max():+.2f} -> {ACT[int(q1[i].argmax())]}")
check("000", spec, show=())
