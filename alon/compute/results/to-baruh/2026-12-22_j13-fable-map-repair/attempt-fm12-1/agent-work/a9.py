import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
t, r = load("000"); L = labels(t)
S0 = L["ground"] & L["wall_r"] & L["same4"]
print("S0 count", S0.sum(), " by episode:", np.bincount(t["episode"][S0], minlength=30))
print("mario col hist:", np.bincount(L["mc"][L["mc"]>=0], minlength=16))
print("mario row hist:", np.bincount(L["mr"][L["mr"]>=0], minlength=13))
q = t["q"]; g = ~t["random"]
print("S0 greedy action hist:", np.bincount(t["action"][S0&g], minlength=12))
# unique S0 states (by picture) and their Q
seen = {}
for i in np.flatnonzero(S0):
    key = t["picture"][i].tobytes()
    seen.setdefault(key, []).append(i)
print("unique S0 pictures:", len(seen))
print("                 " + " ".join(f"{a:>6s}" for a in ACT))
for key, ii in sorted(seen.items(), key=lambda kv: -len(kv[1])):
    i = ii[0]; qq = q[i]
    print(f"n={len(ii):4d} ep{t['episode'][i]:2d} x{t['x_before'][i]:5d} M@({L['mr'][i]},{L['mc'][i]}) " + " ".join(f"{v:6.2f}" for v in qq-qq.max()) + f" max={qq.max():.1f}")
