import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels; from spec import specific
w = dict(np.load("work/try5.npz")); W8 = w["8.weight"]
t, r = load("005"); L = labels(t)
H = t["hidden"]; q = t["q"]; x = t["x_before"]; ep = t["episode"]; act = t["action"]
A = [2,4,5,7,9]; NA=[0,1,3,6,8,10,11]
mA = q[:,A].max(1) - q[:,NA].max(1)
# all first-pass "falling at row 9, one above ground" states at x 640..700
first = np.zeros(len(x), bool)
for e in range(30):
    mx = -1
    for i in np.flatnonzero(ep==e):
        if x[i] > mx: first[i] = True; mx = x[i]
zone = first & (x>=640) & (x<=700) & (L["mr"]==9) & (L["dr"]>0) & L["air"]
print("falling at row 9, x 640-700 (first pass): ep, x, action, mA, h37, h178, h150, h135, h415, h257, ends")
for i in np.flatnonzero(zone):
    print(f"   ep{ep[i]:2d} x={x[i]} {ACT[act[i]]:6s}{'*' if t['random'][i] else ' '} mA={mA[i]:+.2f}  h37={H[i,37]:5.1f} h178={H[i,178]:5.1f} h150={H[i,150]:5.1f} h135={H[i,135]:5.1f} h415={H[i,415]:5.1f} h257={H[i,257]:5.1f}  [{r['episodes'][ep[i]]['max_x']}]")
tg = zone & (mA > 0)
if tg.sum():
    order = specific(H, tg, top=10, label="[falling at row 9 after pipe 2 with A preferred]")
    pref = W8[A].mean(0) - W8[NA].mean(0)
    for h in order: print(f"  unit {h:4d}: A-pref {pref[h]:+.3f} act {np.round(H[tg][:,h],1)}")
