"""Subset penalties: margin of the penalized set over the rest, by category; and exact flip counts."""
import numpy as np
from common import *

t = load_trace()
q, x, ep, st, act, rnd = t["q"], t["x_before"], t["episode"], t["step"], t["action"], t["random"]
c = np.load(ROOT / "work" / "agents" / "action-prior" / "context.npz")
phase, reg = c["phase"], c["reg"]
cat = category(q.max(1))
g = ~rnd
old = q.argmax(1)

SUBSETS = {
    "A,LAB,up {5,9,11}": [5, 9, 11],
    "A,L*,down,up {5,6,7,8,9,10,11} (all but noop)": [5, 6, 7, 8, 9, 10, 11],
    "A,L,LB,LAB,down,up (not noop, not L+A)": [5, 6, 8, 9, 10, 11],
    "left variants {6,7,8,9}": [6, 7, 8, 9],
    "A alone {5}": [5],
    "up {11}": [11],
    "down {10}": [10],
    "noop {0}": [0],
    "all non-right": list(NONRIGHT),
}
pct = (10, 25, 50, 75, 90, 95)
for name, S in SUBSETS.items():
    S = np.array(S)
    rest = np.setdiff1d(np.arange(12), S)
    Ms = q[:, S].max(1) - q[:, rest].max(1)    # >0: chosen action is in S
    print(f"\n### penalize {name}")
    for cc in (2, 1, 0):
        mk = g & (cat == cc)
        pos = Ms[mk & (Ms > 0)]
        s = f"  {CATN[cc]:13s} chosen-in-set {len(pos):5d}/{mk.sum():5d}"
        if len(pos):
            s += "  margin over rest: " + " ".join(f"p{p}={np.percentile(pos, p):.2f}" for p in pct)
        print(s)
    for P in (0.5, 1.0):
        d = np.zeros(12, np.float32)
        d[S] = -P
        new = (q + d).argmax(1)
        ch = (new != old) & g
        out = []
        for cc in (2, 1, 0):
            mk = g & (cat == cc)
            hn = np.bincount(new[ch & mk], minlength=12)
            nr = np.isin(new[ch & mk], NONRIGHT).sum()
            out.append(f"{CATN[cc]}: {ch[mk].sum()}/{mk.sum()} ({ch[mk].mean()*100:.1f}%) -> nonright {nr}")
        print(f"   P={P}: " + " | ".join(out))
        mk = g & (cat == 0) & ch
        hn = np.bincount(new[mk], minlength=12)
        print("        stuck new actions:", {NAMES[a]: int(hn[a]) for a in range(12) if hn[a]})
        mk = g & (cat >= 1) & ch
        hn = np.bincount(new[mk], minlength=12)
        ho = np.bincount(old[mk], minlength=12)
        print("        normal+interm old:", {NAMES[a]: int(ho[a]) for a in range(12) if ho[a]}, " new:", {NAMES[a]: int(hn[a]) for a in range(12) if hn[a]})
