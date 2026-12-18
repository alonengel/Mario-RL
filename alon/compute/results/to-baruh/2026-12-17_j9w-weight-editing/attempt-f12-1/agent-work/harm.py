import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
w = dict(np.load("base.npz")); W9 = w["9.weight"]; b9 = w["9.bias"]
call = "001"
t = np.load("log/calls/%s/trace.npz"%call)
z = np.load("work/pre2_%s.npz"%call); pre = z["pre"]; units = list(z["units"]); valid = z["valid"]
P = {u: pre[:,i] for i,u in enumerate(units)}
h = t["hidden"].astype(np.float32); x = t["x_before"]; ep = t["episode"]; st = t["step"]; a = t["action"]; rnd = t["random"]
q0 = h @ W9.T + b9; a0 = q0.argmax(1)
s = h[:,349]; d = h[:,463]
Aset = np.isin(a0, [2,4,5,7,9]); nonA1 = np.isin(a, [0,1,3,6,8,10,11])
harm = valid & Aset & nonA1 & (~rnd) & (q0.max(1) > 10) & (s > 0.5)
print("harm states in call 001 (base would press A, step-1 network chose a no-A action, max Q > 10):", harm.sum())
for i in np.flatnonzero(harm):
    print(" ep%2d s%4d x%5d base a=%d chosen %d | s %5.1f d %5.1f | q0max %5.1f q0[4] %5.1f q0[1] %5.1f | M267 %5.1f M471 %5.1f M102 %5.1f | h137 %4.1f h322 %4.1f h367 %4.1f h432 %4.1f" % (
        ep[i], st[i], x[i], a0[i], a[i], s[i], d[i], q0[i].max(), q0[i,4], q0[i,1], P[267][i], P[471][i], P[102][i], h[i,137], h[i,322], h[i,367], h[i,432]))
