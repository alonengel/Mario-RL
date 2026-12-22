import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
import edits
for call in ("000","001"):
    t, r = load(call); L = labels(t)
    H = t["hidden"]; pic = t["picture"]
    bs = H[:,edits.BB].sum(1); nact = (H>0.01).sum(1)
    silent = (bs < 5)
    n = len(pic)
    wd = np.full(n, 9)   # distance to first solid on the right at Mario's row (1 = adjacent), 9 = none within 8
    for i in range(n):
        r_, c_ = L["mr"][i], L["mc"][i]
        if r_ < 0: continue
        for d in range(1, 9):
            if c_+d < 16 and pic[i, r_, c_+d] == 1: wd[i] = d; break
    print(f"== call {call}: silent states {silent.sum()}")
    print("ground/air, wall distance | n | unique pics | 487: min q10 med q90 max | frac 487<9.5")
    for gname, gm in (("ground", L["ground"]), ("air", L["air"])):
        for d in (1,2,3,4,5,9):
            m = silent & gm & (wd==d) & L["has_m"]
            if m.sum()==0: continue
            a = H[m][:,487]
            uniq = len({pic[i].tobytes() for i in np.flatnonzero(m)})
            print(f"{gname:6s} wd={d} | {m.sum():5d} | {uniq:4d} | {a.min():5.1f} {np.quantile(a,.1):5.1f} {np.median(a):5.1f} {np.quantile(a,.9):5.1f} {a.max():5.1f} | {(a<9.5).mean():.2f}")
    # by mario column for ground wd==1 and wd>=2
    for d, dn in ((1,"adjacent"),(2,"wd=2")):
        for c in range(0,10):
            m = silent & L["ground"] & (wd==d) & (L["mc"]==c)
            if m.sum(): 
                a = H[m][:,487]; print(f"   ground {dn} col {c}: n={m.sum():4d} 487 q10 {np.quantile(a,.1):5.1f} med {np.median(a):5.1f} q90 {np.quantile(a,.9):5.1f}   rows: {np.bincount(L['mr'][m], minlength=13)}")
