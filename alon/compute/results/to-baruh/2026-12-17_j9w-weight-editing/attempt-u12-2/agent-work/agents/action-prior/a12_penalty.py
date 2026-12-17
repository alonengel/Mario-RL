"""Offline effect of 9.bias penalties (exact: Q_new = q + delta_b9) on recorded greedy decisions.
Reports flips by category, region, phase, and what the new action is (with A-status)."""
import numpy as np
from common import *

t = load_trace()
q, x, ep, st, act, rnd = t["q"], t["x_before"], t["episode"], t["step"], t["action"], t["random"]
c = np.load(ROOT / "work" / "agents" / "action-prior" / "context.npz")
phase, reg = c["phase"], c["reg"]
mq = q.max(1)
cat = category(mq)
g = ~rnd
old = q.argmax(1)


def report(label, delta):
    qn = q + delta[None, :]
    new = qn.argmax(1)
    ch = (new != old) & g
    print(f"\n##### {label}: delta b9 = {np.round(delta, 3).tolist()}")
    for cc in (2, 1, 0):
        mk = g & (cat == cc)
        nr = mk & np.isin(old, NONRIGHT)
        print(f"  {CATN[cc]:13s}: changed {ch[mk].sum():5d}/{mk.sum():5d} ({ch[mk].mean()*100:5.1f}%), of non-right choices {ch[nr].sum()}/{nr.sum()} ({(ch[nr].mean()*100 if nr.sum() else 0):5.1f}%)")
        if ch[mk].sum():
            hn = np.bincount(new[ch & mk], minlength=12)
            ho = np.bincount(old[ch & mk], minlength=12)
            print("      old:", {NAMES[a]: int(ho[a]) for a in range(12) if ho[a]})
            print("      new:", {NAMES[a]: int(hn[a]) for a in range(12) if hn[a]})
            aa = HAS_A[old[ch & mk]], HAS_A[new[ch & mk]]
            print(f"      A-status old->new: A->A {int((aa[0] & aa[1]).sum())}, A->noA {int((aa[0] & ~aa[1]).sum())}, noA->A {int((~aa[0] & aa[1]).sum())}, noA->noA {int((~aa[0] & ~aa[1]).sum())}")
            print("      by phase:", {p: int((ch & mk & (phase == p)).sum()) for p in "GUD?"})
    mk = g & (cat >= 1)
    print("  normal+interm changes by region:")
    for r in sorted(set(reg)):
        mm = mk & (reg == r)
        if ch[mm].sum():
            hn = np.bincount(new[ch & mm], minlength=12)
            ho = np.bincount(old[ch & mm], minlength=12)
            print(f"    {r:24s} {ch[mm].sum():4d}/{mm.sum():4d}  old " + ",".join(f"{NAMES[a]}:{ho[a]}" for a in np.argsort(-ho)[:3] if ho[a]) +
                  "  new " + ",".join(f"{NAMES[a]}:{hn[a]}" for a in np.argsort(-hn)[:3] if hn[a]))
    mk = g & (cat == 0)
    print("  stuck changes by episode (changed/total, new action top):")
    for e in np.unique(ep[mk]):
        mm = mk & (ep == e)
        if mm.sum() < 20:
            continue
        hn = np.bincount(new[mm], minlength=12)
        print(f"    ep {e:2d} x~{np.bincount(x[mm]).argmax()}: {ch[mm].sum():4d}/{mm.sum():4d}  new greedy dist: " + ",".join(f"{NAMES[a]}:{hn[a]}" for a in np.argsort(-hn)[:4] if hn[a]))
    return new


import sys
P = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
d = np.zeros(12, np.float32)
d[NONRIGHT] = -P
report(f"all non-right -P (P={P})", d)
