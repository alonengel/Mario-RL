import numpy as np, sys
sys.path.insert(0, "work")
from feat import head
t = np.load("log/calls/000/trace.npz"); w = dict(np.load("base.npz"))
X = np.load("work/X_000.npy"); L = np.load("work/loc_000.npz")
ep = t["episode"]; st = t["step"]; x = t["x_before"]; a = t["action"]; r = t["random"]
q, h, pre = head(w, X)
e, s0, s1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
U = [137, 322, 349, 367, 379, 432, 463, 244, 335, 129, 79, 102]
m = np.flatnonzero((ep == e) & (st >= s0) & (st <= s1))
print("step    x  a   maxQ |" + " ".join(f"u{u:3d} " for u in U) + "| jrow js   wrow ws")
for i in m:
    print(f"{st[i]:4d} {x[i]:4d} {a[i]:2d}{'*' if r[i] else ' '} {q[i].max():6.1f} |" + " ".join(f"{pre[i, u]:5.1f}" for u in U) + f"| {L['jrow'][i]:3d} {L['js'][i]:.2f} {L['wrow'][i]:3d} {L['ws'][i]:.2f}")
