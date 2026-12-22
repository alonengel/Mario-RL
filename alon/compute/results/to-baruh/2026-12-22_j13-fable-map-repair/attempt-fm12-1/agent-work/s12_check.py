import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
base = dict(np.load("work/try5.npz"))
A = [2,4,5,7,9]; NA=[0,1,3,6,8,10,11]
spec = eval(sys.argv[2]); call = sys.argv[1]
w = {k: v.copy() for k, v in base.items()}
for u, d in spec.items():
    for a in A: w["8.weight"][a, u] -= np.float32(d)
t, r = load(call); L = labels(t); S, valid = stacks(t)
x = t["x_before"]; ep = t["episode"]; H = t["hidden"]
q0, _ = run(base, S); a0 = q0.argmax(1); q1, _ = run(w, S); a1 = q1.argmax(1); ch = (a0!=a1) & valid
dr = L["dr"]
cls = np.array(["rising" if dr[i]<0 else ("fall-air" if dr[i]>0 and L["air"][i] else ("landed" if dr[i]>0 else ("ground" if L["ground"][i] else "apex"))) for i in range(len(x))])
from collections import Counter
print(f"call {call}: extra {spec}: changed {ch.sum()} of {valid.sum()}  by class: {dict(Counter(str(c) for c in cls[ch]))}")
for i in np.flatnonzero(ch):
    if cls[i] in ("ground","landed","rising"):
        print(f"    ep{ep[i]:2d} x={x[i]:5d} M@({L['mr'][i]},{L['mc'][i]}) {cls[i]:8s} " + " ".join(f"h{u}={H[i,u]:.1f}" for u in spec) + f" {ACT[a0[i]]} -> {ACT[a1[i]]} (mA was {q0[i,A].max()-q0[i,NA].max():+.2f}) [ends {r['episodes'][ep[i]]['max_x']}]")
print("x 1765-1790 states at rows 9-10 (falling / landing) in the Koopa zone:")
for i in np.flatnonzero((x>=1765)&(x<=1792)&(L["mr"]>=9)&(L["mr"]<=10)&np.isin(ep,[0,1,25])):
    print(f"   ep{ep[i]} x={x[i]} row {L['mr'][i]} {cls[i]:8s} mA old {q0[i,A].max()-q0[i,NA].max():+.2f} new {q1[i,A].max()-q1[i,NA].max():+.2f} -> {ACT[int(q1[i].argmax())]}  (h37={H[i,37]:.1f})")
