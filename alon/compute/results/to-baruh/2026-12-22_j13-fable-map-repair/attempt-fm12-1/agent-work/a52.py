import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels; from spec import specific
w = dict(np.load("work/trial2.npz")); W8 = w["8.weight"]
t, r = load("009"); L = labels(t)
H = t["hidden"]; q = t["q"]; x = t["x_before"]; ep = t["episode"]; act = t["action"]
A = [2,4,5,7,9]; NA=[0,1,3,6,8,10,11]
mA = q[:,A].max(1) - q[:,NA].max(1)
first = np.zeros(len(x), bool)
for e in range(30):
    mx = -1
    for i in np.flatnonzero(ep==e):
        if x[i] > mx: first[i] = True; mx = x[i]
zone = first & (x>=822) & (x<=860) & (L["mr"]==9) & (L["dr"]>0) & L["air"]
bad = zone & (mA>0); good = zone & (mA<=0)
print("bad:", [(int(ep[i]),int(x[i]),round(float(mA[i]),2)) for i in np.flatnonzero(bad)])
print("good:", [(int(ep[i]),int(x[i]),round(float(mA[i]),2)) for i in np.flatnonzero(good)])
pref = W8[A].mean(0) - W8[NA].mean(0)
order = specific(H, zone, top=10, label="[falling at row 9 before pipe 4, all]")
for h in order: print(f"  unit {h:4d}: A-pref {pref[h]:+.3f} | bad {np.round(H[bad][:,h],1)} | good {np.round(H[good][:,h],1)}")
# units whose activation differs most between bad and good
d = H[bad].mean(0) - H[good].mean(0)
print("units higher in bad than good:")
for h in np.argsort(-d)[:10]: print(f"  unit {h:4d}: A-pref {pref[h]:+.3f} | bad {np.round(H[bad][:,h],1)} | good {np.round(H[good][:,h],1)} | overall frac>3: {(H[:,h]>3).mean():.3f}")
print("contribution to A-preference, bad minus good:")
C = H*pref[None,:]; dc = C[bad].mean(0) - C[good].mean(0)
for h in np.argsort(-dc)[:10]: print(f"  unit {h:4d}: A-pref {pref[h]:+.3f} | contrib bad {C[bad][:,h].mean():+.2f} good {C[good][:,h].mean():+.2f} | act bad {np.round(H[bad][:,h],1)} good {np.round(H[good][:,h],1)}")
