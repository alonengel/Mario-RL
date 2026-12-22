import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
import edits
t, r = load("004"); L = labels(t)
H = t["hidden"]; q = t["q"]; x = t["x_before"]; ep = t["episode"]; act = t["action"]; pic = t["picture"]; g = ~t["random"]
bs = H[:,edits.BB].sum(1)
A = [2,4,5,7,9]; NA=[0,1,3,6,8,10,11]
mA = q[:,A].max(1) - q[:,NA].max(1)
n = len(x); dr = L["dr"]
# "about to land": in the air, moved down, and the cell two below Mario is solid (one empty cell between Mario and the ground)
about = np.zeros(n, bool)
for i in range(n):
    r_, c_ = L["mr"][i], L["mc"][i]
    if r_ < 0 or r_+2 > 12: continue
    about[i] = L["air"][i] and dr[i] > 0 and pic[i, r_+1, c_] == 0 and pic[i, r_+2, c_] == 1
cls = [("about to land (1 above ground, falling)", about), ("falling, higher up", (dr>0)&L["air"]&~about), ("just landed", (dr>0)&L["ground"]), ("ground stable", (dr==0)&L["ground"]), ("rising", dr<0), ("apex", (dr==0)&L["air"])]
for u in (37, 150, 135, 415, 178):
    print(f"unit {u}: class | n (normal regime) | frac h>3 | h quantiles 10/50/90 | A chosen frac | mean mA")
    for name, m in cls:
        mm = m & L["has_m"] & (bs>150)
        a = H[mm][:,u]
        print(f"   {name:40s} | {mm.sum():5d} | {(a>3).mean():.2f} | {np.quantile(a,.1):5.1f} {np.median(a):5.1f} {np.quantile(a,.9):5.1f} | {np.isin(act[mm&g],A).mean():.2f} | {mA[mm].mean():+.2f}")
m = about & L["has_m"] & (bs>150)
print("about-to-land states where A is the greedy choice:", (m & (mA>0)).sum(), "of", m.sum(), "; with unit 37 > 3:", (m&(mA>0)&(H[:,37]>3)).sum(), " margin quantiles there:", np.round(np.quantile(mA[m&(mA>0)],[.25,.5,.75,.9]),2))
