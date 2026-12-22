import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
t, r = load("000"); L = labels(t)
H = t["hidden"]; q = t["q"]; act = t["action"]; g = ~t["random"]
BB = [426,350,338,480,79,454,508,116,180,60,63,266,90,57]
ASC = [318,277,402,158,254,289,95,503,469,189,286,386,263,113]
bs = H[:,BB].sum(1); nact = (H>0.01).sum(1); sasc = H[:,ASC].sum(1)
sq = np.sort(q,1); gap = sq[:,-1]-sq[:,-2]
dr = L["dr"]; dx = L["dx"]; mc = L["mc"]
print("col  class  | n | backbone q25/50/75 | n_active med | asc-sum med | qmax med | gap med | greedy action hist")
for cols, cname in (((0,1),"0-1"),((2,3,4),"2-4"),((5,),"5"),((6,),"6"),((7,8),"7-8")):
    for name, m in (("asc", dr<0), ("desc", dr>0), ("same&air", (dr==0)&L["air"]), ("ground dx>0", (dr==0)&L["ground"]&(dx>0)), ("ground dx<=0", (dr==0)&L["ground"]&(dx<=0))):
        mm = np.isin(mc, cols) & m & L["has_m"]
        if mm.sum() < 5: continue
        print(f"{cname:4s} {name:13s}| {mm.sum():5d} | {np.quantile(bs[mm],.25):6.1f} {np.median(bs[mm]):6.1f} {np.quantile(bs[mm],.75):6.1f} | {np.median(nact[mm]):4.0f} | {np.median(sasc[mm]):6.1f} | {np.median(q[mm].max(1)):6.1f} | {np.median(gap[mm]):.2f} | {np.bincount(act[mm&g], minlength=12)}")
