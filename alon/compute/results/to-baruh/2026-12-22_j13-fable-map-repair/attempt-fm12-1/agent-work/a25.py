import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
import edits
t, r = load("000"); L = labels(t)
H = t["hidden"]; q = t["q"]; act = t["action"]; ep = t["episode"]; g = ~t["random"]; x = t["x_before"]
bs = H[:,edits.BB].sum(1); normal = bs>150
for a in (6,7,8,9):
    for cname, cm in (("ground", L["ground"]), ("air", L["air"])):
        m = normal & g & (act==a) & cm & L["has_m"]
        hist = np.bincount(x[m]//100, minlength=32)
        print(f"{ACT[a]:6s} {cname:6s} n={m.sum():4d} by x/100:", " ".join(f"{i}:{c}" for i,c in enumerate(hist) if c))
# what follows L+B on ground at x 1300-1345: covered. Elsewhere: list episodes/positions with 2+ consecutive ground left actions in normal regime
print()
m = normal & g & np.isin(act,[6,8]) & L["ground"]
runs = []
i = 0; n = len(act)
while i < n:
    if m[i]:
        j = i
        while j+1 < n and m[j+1] and ep[j+1]==ep[i]: j += 1
        runs.append((int(ep[i]), int(x[i]), j-i+1)); i = j+1
    else: i += 1
from collections import Counter
c = Counter((rx//50*50, ln) for _, rx, ln in runs)
print("ground braking runs (x bin of 50, run length): count")
for k in sorted(c): print(k, c[k])
