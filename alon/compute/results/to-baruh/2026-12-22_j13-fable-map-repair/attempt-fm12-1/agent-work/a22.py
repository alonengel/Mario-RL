import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
t, r = load("000"); L = labels(t)
H = t["hidden"]; q = t["q"]; act = t["action"]; g = ~t["random"]
BB = [426,350,338,480,79,454,508,116,180,60,63,266,90,57]
ASC = [318,277,402,158,254,289,95,503,469,189,286,386,263,113]
GRD = [38,288,482,155,315,280,256,146,353]
bs = H[:,BB].sum(1); sa = H[:,ASC].sum(1); sg = H[:,GRD].sum(1)
Aset = [2,4,5,7,9]; nonA = [0,1,3,6,8,10,11]
m_A = q[:,Aset].max(1) - q[:,nonA].max(1)
dr = L["dr"]; has = L["has_m"]
prev_dr = np.roll(dr,1); prev_dr[0]=0
prevA = np.roll(np.isin(act,Aset),1); prevA[0]=False
normal = bs > 150
cl = [("descA", has&(dr>0)&L["air"]), ("jland", has&(dr>0)&L["ground"]), ("gstab2", has&(dr==0)&(prev_dr==0)&L["ground"]), ("asc", has&(dr<0)), ("apex", has&(dr==0)&L["air"])]
qs = [.05,.25,.5,.75,.95]
print("NORMAL regime (backbone>150). class | n | margin QA-QnonA quantiles | frac A chosen | asc-sum quantiles | ground-sum quantiles | bs quantiles")
for name, m in cl:
    mm = m & normal
    print(f"{name:7s} | {mm.sum():5d} | " + " ".join(f"{x:6.2f}" for x in np.quantile(m_A[mm], qs)) + f" | {np.isin(act[mm&g],Aset).mean():.2f} | " + " ".join(f"{x:6.1f}" for x in np.quantile(sa[mm], qs)) + " | " + " ".join(f"{x:6.1f}" for x in np.quantile(sg[mm], qs)) + " | " + " ".join(f"{x:5.0f}" for x in np.quantile(bs[mm], qs)))
# fresh jump initiations on the ground in normal regime
gst = cl[2][1] & normal & g
fresh = gst & np.isin(act,Aset) & ~prevA
held = gst & np.isin(act,Aset) & prevA
print("ground-stable normal: fresh A presses:", fresh.sum(), " margin quantiles:", np.round(np.quantile(m_A[fresh], [.05,.1,.25,.5,.75,.9]),2))
print("ground-stable normal: A chosen while A already held (wasted):", held.sum(), " margin quantiles:", np.round(np.quantile(m_A[held], [.05,.1,.25,.5,.75,.9]),2))
print("fresh presses by margin bucket (<0.5, 0.5-1.5, 1.5-3, >3):", [(int(((m_A[fresh]>=a)&(m_A[fresh]<b)).sum())) for a,b in ((-9,0.5),(0.5,1.5),(1.5,3),(3,99))])
# was the jump 'successful' (Mario row decreases within next 2 decisions)?
