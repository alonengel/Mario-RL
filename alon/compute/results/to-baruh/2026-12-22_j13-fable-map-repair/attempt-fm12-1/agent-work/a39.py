import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels; from spec import specific
w0 = dict(np.load("base.npz")); W8 = w0["8.weight"]
t, r = load("003"); L = labels(t)
H = t["hidden"]; q = t["q"]; x = t["x_before"]; ep = t["episode"]; act = t["action"]
first = np.zeros(len(x), bool)
for e in range(30):
    mx = -1
    for i in np.flatnonzero(ep==e):
        if x[i] > mx: first[i] = True; mx = x[i]
A = [2,4,5,7,9]; NA=[0,1,3,6,8,10,11]
mA = q[:,A].max(1) - q[:,NA].max(1)
zone = first & (x>=830) & (x<=885) & (L["mr"]==9) & (L["dr"]>0) & L["air"]
bad = zone & (mA>0); good = zone & (mA<=0)
print("zone states:", zone.sum(), "bad (A preferred):", [(int(ep[i]),int(x[i]),round(float(mA[i]),2)) for i in np.flatnonzero(bad)], "good:", [(int(ep[i]),int(x[i]),round(float(mA[i]),2)) for i in np.flatnonzero(good)])
order = specific(H, zone, top=12, label="[falling at row 9 before pipe 4: all]")
order2 = specific(H, bad, top=12, label="[... bad only]")
pref = W8[A].mean(0) - W8[NA].mean(0)
for h in list(order[:8]) + list(order2[:8]):
    print(f"  unit {h:4d}: A-pref {pref[h]:+.3f} | act in bad {np.round(H[bad][:,h],1)} | act in good {np.round(H[good][:,h],1)}")
