import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
base = dict(np.load("work/try4.npz"))
call = sys.argv[1]; d37 = float(sys.argv[2]); d150 = float(sys.argv[3])
t, r = load(call); L = labels(t); S, valid = stacks(t)
x = t["x_before"]; ep = t["episode"]; H = t["hidden"]
A = [2,4,5,7,9]; NA=[0,1,3,6,8,10,11]
q0, _ = run(base, S); a0 = q0.argmax(1)
w = {k: v.copy() for k, v in base.items()}
for a in A:
    w["8.weight"][a, 37] -= np.float32(d37); w["8.weight"][a, 150] -= np.float32(d150)
q1, _ = run(w, S); a1 = q1.argmax(1); ch = (a0!=a1) & valid
dr = L["dr"]
cls = np.array(["rising" if dr[i]<0 else ("fall-air" if dr[i]>0 and L["air"][i] else ("landed" if dr[i]>0 else ("ground" if L["ground"][i] else "apex"))) for i in range(len(x))])
print(f"call {call}: d37={d37} d150={d150}: changed {ch.sum()} of {valid.sum()}")
from collections import Counter
print("  by class:", dict(Counter(cls[ch])))
print("  A -> nonA:", (ch & np.isin(a0,A) & ~np.isin(a1,A)).sum(), "  A -> other A:", (ch & np.isin(a0,A) & np.isin(a1,A)).sum(), "  nonA -> *:", (ch & ~np.isin(a0,A)).sum())
for i in np.flatnonzero(ch):
    if cls[i] in ("ground","landed","rising") or len(sys.argv)>4:
        print(f"    ep{ep[i]:2d} x={x[i]:5d} M@({L['mr'][i]},{L['mc'][i]}) {cls[i]:8s} h37={H[i,37]:5.1f} h150={H[i,150]:5.1f} {ACT[a0[i]]} -> {ACT[a1[i]]} (old margin {q0[i,a0[i]]-q0[i,a1[i]]:.2f}; mA was {q0[i,A].max()-q0[i,NA].max():+.2f}) [ends {r['episodes'][ep[i]]['max_x']}]")
