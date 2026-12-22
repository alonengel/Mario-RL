import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
t, r = load("000"); L = labels(t)
w = dict(np.load("base.npz")); W8 = w["8.weight"]
H = t["hidden"]; n = len(H)
live = np.flatnonzero((H>0).mean(0) > 0.002)
print("live units:", len(live))
has = L["has_m"]; 
desc = has & (L["dr"]>0); asc = has & (L["dr"]<0); flat_air = has & (L["dr"]==0) & L["air"]; ground = has & L["ground"] & (L["dr"]==0) & ~L["same4"]
frozen = L["same4"]
print("counts: desc", desc.sum(), "asc", asc.sum(), "flat_air", flat_air.sum(), "ground(moving)", ground.sum(), "frozen", frozen.sum())
Aset = [2,4,5,7,9]; nonA = [0,1,3,6,8,10,11]; Rset=[1,2,3,4]; Lset=[6,7,8,9]
print("unit  freq   mean | m_desc m_asc m_flat m_grnd m_frz | W8: A-nonA  R-L   | top action cols")
rows = []
for h in live:
    a = H[:,h]
    col = W8[:,h]
    rows.append((h, (a>0).mean(), a.mean(), a[desc].mean(), a[asc].mean(), a[flat_air].mean(), a[ground].mean(), a[frozen].mean(), col[Aset].mean()-col[nonA].mean(), col[Rset].mean()-col[Lset].mean()))
rows.sort(key=lambda z: -z[2])
for z in rows:
    print(f"{z[0]:4d} {z[1]:.3f} {z[2]:6.2f} | {z[3]:6.2f} {z[4]:6.2f} {z[5]:6.2f} {z[6]:6.2f} {z[7]:6.2f} | {z[8]:6.3f} {z[9]:6.3f}")
