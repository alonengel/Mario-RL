import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
import edits
t, r = load("000"); L = labels(t)
H = t["hidden"]; q = t["q"]; act = t["action"]; g = ~t["random"]; pic = t["picture"]; ep = t["episode"]
bs = H[:,edits.BB].sum(1); normal = bs>150
A = edits.A_ACT; NA = edits.NONA
mA = q[:,A].max(1) - q[:,NA].max(1)
dr = L["dr"]; prev_dr = np.roll(dr,1); prev_dr[0]=0
prevA = np.roll(np.isin(act,A),1); prevA[0]=False
n = len(act)
# enemy distance ahead on Mario's row (cells), wall distance ahead, pit ahead (no ground at row 11 within k cells)
ed = np.full(n, 9); wd = np.full(n, 9); pd = np.full(n, 9)
for i in range(n):
    r_, c_ = L["mr"][i], L["mc"][i]
    if r_ < 0: continue
    for d in range(1, 7):
        if c_+d >= 16: break
        if ed[i]==9 and (pic[i, max(r_-1,0):r_+1, c_+d]==2).any(): ed[i] = d
        if wd[i]==9 and pic[i, r_, c_+d]==1: wd[i] = d
        if pd[i]==9 and r_+1 < 13 and pic[i, r_+1, c_+d]==0 and L["ground"][i]: pd[i] = d
gst = normal & g & L["has_m"] & L["ground"] & (dr==0) & (prev_dr==0)
fresh = gst & np.isin(act, A) & ~prevA
def desc(m, name):
    x = mA[m]
    print(f"{name:40s} n={m.sum():4d} margin q10 {np.quantile(x,.1):6.2f} q25 {np.quantile(x,.25):6.2f} med {np.median(x):6.2f} | <1: {(x<1).mean():.2f} <2: {(x<2).mean():.2f} <3: {(x<3).mean():.2f}")
desc(fresh, "all fresh ground A presses (normal)")
desc(fresh & (ed<=4), "  enemy within 4 cells ahead")
desc(fresh & (ed>4) & (wd<=3), "  wall within 3 cells ahead (no enemy)")
desc(fresh & (ed>4) & (wd>3) & (pd<=3), "  pit within 3 cells (no enemy/wall)")
desc(fresh & (ed>4) & (wd>3) & (pd>3), "  nothing ahead")
# how often the network does NOT jump on the ground with an enemy within 2 cells, and the margin there
near = gst & (ed<=2)
print("ground, enemy within 2 cells: n", near.sum(), " A chosen:", np.isin(act[near],A).mean(), " margin quantiles", np.round(np.quantile(mA[near],[.1,.25,.5,.75,.9]),2))
