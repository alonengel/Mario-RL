import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
base = dict(np.load("work/try4.npz"))
A = [2,4,5,7,9]; NA=[0,1,3,6,8,10,11]
def apply(w, spec):
    w = {k: v.copy() for k, v in w.items()}
    for u, d in spec.items():
        for a in A: w["8.weight"][a, u] -= np.float32(d)
    return w
def check(call, spec, show=("ground","landed","rising")):
    t, r = load(call); L = labels(t); S, valid = stacks(t)
    x = t["x_before"]; ep = t["episode"]; H = t["hidden"]
    q0, _ = run(base, S); a0 = q0.argmax(1)
    q1, _ = run(apply(base, spec), S); a1 = q1.argmax(1); ch = (a0!=a1) & valid
    dr = L["dr"]
    cls = np.array(["rising" if dr[i]<0 else ("fall-air" if dr[i]>0 and L["air"][i] else ("landed" if dr[i]>0 else ("ground" if L["ground"][i] else "apex"))) for i in range(len(x))])
    from collections import Counter
    print(f"call {call}: {spec}: changed {ch.sum()} of {valid.sum()}  by class: {dict(Counter(str(c) for c in cls[ch]))}")
    for i in np.flatnonzero(ch):
        if cls[i] in show:
            print(f"    ep{ep[i]:2d} x={x[i]:5d} M@({L['mr'][i]},{L['mc'][i]}) {cls[i]:8s} " + " ".join(f"h{u}={H[i,u]:.1f}" for u in spec) + f" {ACT[a0[i]]} -> {ACT[a1[i]]} (mA was {q0[i,A].max()-q0[i,NA].max():+.2f}) [ends {r['episodes'][ep[i]]['max_x']}]")
    return t, L, q0, q1, cls
if __name__ == "__main__":
    spec = {37: 0.2, 135: 0.15, 415: 0.15, 178: 0.05}
    t, L, q0, q1, cls = check("004", spec)
    # the target states
    x = t["x_before"]; ep = t["episode"]
    print("targets after edit (mA new):")
    for e, lo, hi, row in ((0,1770,1778,9),(9,1770,1778,9),(20,276,284,9),(29,268,274,9)):
        for i in np.flatnonzero((ep==e)&(x>=lo)&(x<=hi)&(L["mr"]==row)):
            print(f"   ep{e} x={x[i]} mA old {q0[i,A].max()-q0[i,NA].max():+.2f} new {q1[i,A].max()-q1[i,NA].max():+.2f} -> {ACT[int(q1[i].argmax())]}")
    # the landing states right after (row 10 at x 1780-1790, 285-295): keep A?
    for e, lo, hi in ((0,1780,1790),(9,1780,1790),(1,1780,1790),(4,1780,1790),(2,272,284),(9,276,284),(10,276,284)):
        for i in np.flatnonzero((ep==e)&(x>=lo)&(x<=hi)&(L["mr"]==10)):
            print(f"   landing ep{e} x={x[i]} mA old {q0[i,A].max()-q0[i,NA].max():+.2f} new {q1[i,A].max()-q1[i,NA].max():+.2f} -> {ACT[int(q1[i].argmax())]}")
