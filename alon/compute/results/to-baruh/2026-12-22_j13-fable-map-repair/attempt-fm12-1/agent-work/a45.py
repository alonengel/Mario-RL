import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
import edits
for call in ("004",):
    t, r = load(call); L = labels(t)
    H = t["hidden"]; bs = H[:,edits.BB].sum(1); mc = L["mc"]
    for u in (204, 185, 457):
        a = H[:,u]
        print(f"unit {u}: by Mario column: n states | frac h>0.5 | mean h when on")
        for c in range(0, 10):
            m = mc==c
            if m.sum()==0: continue
            on = m & (a>0.5)
            print(f"   col {c}: {m.sum():5d} | {on.sum()/m.sum():.2f} | {a[on].mean() if on.sum() else 0:.2f}   (silent: {(on&(bs<5)).sum()}, semi: {(on&(bs>=5)&(bs<=150)).sum()}, normal: {(on&(bs>150)).sum()})")
