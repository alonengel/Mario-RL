import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels; from spec import specific
w = dict(np.load("work/try4.npz")); W8 = w["8.weight"]
t, r = load("004"); L = labels(t)
H = t["hidden"]; q = t["q"]; x = t["x_before"]; ep = t["episode"]; act = t["action"]
A = [2,4,5,7,9]; NA=[0,1,3,6,8,10,11]
mA = q[:,A].max(1) - q[:,NA].max(1)
tg = (x>=1770)&(x<=1778)&(L["mr"]==9)&(L["dr"]>0)&np.isin(ep,[0,1,4,9])
print("targets:", [(int(ep[i]), int(x[i]), ACT[act[i]], round(float(mA[i]),2)) for i in np.flatnonzero(tg)])
print("                 " + " ".join(f"{a:>6s}" for a in ACT))
for i in np.flatnonzero(tg):
    print(f"ep{ep[i]:2d} x{x[i]:5d}   " + " ".join(f"{v:6.2f}" for v in q[i]-q[i].max()))
order = specific(H, tg, top=14, label="[falling at row 9, x 1774]")
pref = W8[A].mean(0) - W8[NA].mean(0)
C = H*pref[None,:]
for h in order: print(f"  unit {h:4d}: A-pref {pref[h]:+.3f} act {np.round(H[tg][:,h],1)}")
print("largest positive contributions to A-preference in targets:")
cm = C[tg].mean(0)
for h in np.argsort(-cm)[:12]:
    other = ~tg
    print(f"  {h:4d}: A-pref {pref[h]:+.3f} act {np.round(H[tg][:,h],1)} contrib {cm[h]:+.2f} | elsewhere frac > half-min {(H[other][:,h] > 0.5*H[tg][:,h].min()).mean():.3f}")
