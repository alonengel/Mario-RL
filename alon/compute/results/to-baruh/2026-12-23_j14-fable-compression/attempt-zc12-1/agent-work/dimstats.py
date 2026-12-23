import sys, numpy as np
sys.path.insert(0, "work")
from util import *
from places import samples, template_at
np.set_printoptions(linewidth=250, suppress=True, precision=2)
call, ep, s, code = samples([0])
grid = np.arange(60, 1272, 12.0)
T = np.array([template_at(sc, call, ep, s, code)[0] for sc in grid])
sign = np.sign(T)
cross = (sign[1:] != sign[:-1]).sum(0)
slope = np.abs(np.diff(T, axis=0))
near0 = (np.abs(T) < 0.12).mean(0)
print("dim | zero crossings over 1200 px | median |step| per 12 px at crossings | share of places with |c|<0.12")
for d in range(32):
    cr = sign[1:, d] != sign[:-1, d]
    print(f"{d:3d}  {cross[d]:3d}   {np.median(slope[cr, d]) if cr.any() else 0:5.2f}   {near0[d]:.3f}")
