import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
t, r = load("000"); L = labels(t)
H = t["hidden"]; q = t["q"]
BB = [426,350,338,480,79,454,508,116,180,60,63,266,90,57]
bs = H[:,BB].sum(1); nact = (H>0.01).sum(1)
S = L["same4"]
print("col | n | backbone median | n_active median | qmax median | median top1-top2 gap  (non-frozen states)")
sq = np.sort(q,1); gap = sq[:,-1]-sq[:,-2]
for c in range(-1,12):
    m = (L["mc"]==c) & ~S
    if m.sum()==0: continue
    print(f"{c:3d} | {m.sum():5d} | {np.median(bs[m]):7.1f} | {np.median(nact[m]):5.0f} | {np.median(q[m].max(1)):7.1f} | {np.median(gap[m]):.2f}")
# within col 5: split by dx sign
for c in (4,5,6,7):
    for name, mm in (("dx>0", L["dx"]>0), ("dx==0", L["dx"]==0), ("dx<0", L["dx"]<0)):
        m = (L["mc"]==c) & ~S & mm
        if m.sum(): print(f"col {c} {name}: n={m.sum()} backbone median {np.median(bs[m]):.1f} qmax median {np.median(q[m].max(1)):.1f}")
