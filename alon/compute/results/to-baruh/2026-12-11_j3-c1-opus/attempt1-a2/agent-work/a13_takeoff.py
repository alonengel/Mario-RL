import numpy as np
w = dict(np.load("base.npz")); t = dict(np.load("log/calls/000/trace.npz"))
H = t["hidden"].astype(np.float32); d = w["9.weight"][1] - w["9.weight"][0]; db = w["9.bias"][1]-w["9.bias"][0]
x = t["x_before"]; ep = t["episode"]; q = t["q"]; dq = q[:, 1] - q[:, 0]
takeoffs = {1:1039, 2:1028, 7:1029, 10:1029, 11:1026, 14:1032, 18:1038, 27:1033, 15:1041, 21:1042, 24:1042, 4:1046, 23:1050, 0:1054, 9:1046, 3:1043, 5:1044, 20:1043, 29:1043}
rows = []
for e, xx in takeoffs.items():
    i = np.flatnonzero((ep == e) & (x == xx))[0]
    rows.append(i)
rows = np.array(rows)
C = H[rows] * d
early = rows[:8]; late = rows[8:]
mean_all = C.mean(0)
o = np.argsort(-np.abs(mean_all))[:20]
print("bias diff", db)
print("ep  x     dq   " + " ".join(f"{u:>5d}" for u in o))
for k, i in enumerate(rows):
    print(f"{ep[i]:2d} {x[i]:5d} {dq[i]:+5.2f} " + " ".join(f"{C[k,u]:+5.2f}" for u in o))
print("d           " + " ".join(f"{d[u]:+5.2f}" for u in o))
# also the decision before each takeoff
print("\nprevious decision (one before takeoff):")
for k, i in enumerate(rows):
    j = i - 1
    print(f"{ep[j]:2d} {x[j]:5d} {dq[j]:+5.2f} a{t['action'][j]} " + " ".join(f"{H[j,u]*d[u]:+5.2f}" for u in o))
