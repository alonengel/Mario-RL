import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
w0 = dict(np.load("base.npz"))
w = {k: v.copy() for k, v in w0.items()}
w["8.weight"][8, 438] = np.float32(-0.5)
t, r = load("000"); L = labels(t); S, valid = stacks(t)
q1, _ = run(w, S); q0 = t["q"]
a0 = q0.argmax(1); a1 = q1.argmax(1); ch = (a0!=a1) & valid
x = t["x_before"]; ep = t["episode"]
print("changed decisions:", ch.sum(), "of", valid.sum())
for i in np.flatnonzero(ch):
    print(f"  ep{ep[i]:2d} x={x[i]:5d} h438={t['hidden'][i,438]:5.1f}  {ACT[a0[i]]:6s} -> {ACT[a1[i]]:6s}   (old margin over new choice {q0[i,a0[i]]-q0[i,a1[i]]:.2f})  M@({L['mr'][i]},{L['mc'][i]}) ground={bool(L['ground'][i])}")
