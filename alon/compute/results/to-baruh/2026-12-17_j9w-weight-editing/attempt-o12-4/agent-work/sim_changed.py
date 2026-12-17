import numpy as np
t = np.load("log/calls/000/trace.npz")
ep, st, xb, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
H = t["hidden"].astype(np.float32)
w = dict(np.load("base.npz")); W9, b9 = w["9.weight"].copy(), w["9.bias"].copy()
names = ["NOOP","R","R+A","R+B","RAB","A","L","L+A","L+B","LAB","D","U"]
q0 = H @ W9.T + b9
W = W9.copy(); W[4, 349] += 0.5
q1 = H @ W.T + b9
g0, g1 = q0.argmax(1), q1.argmax(1)
m = (g0 != g1) & (q0.max(1) >= 20)
print("changed decisions with maxQ>=20:", m.sum())
xs = xb[m]
print("x histogram:", np.histogram(xs, bins=[0, 400, 500, 600, 700, 760, 850, 920, 1000, 3200]))
pairs = {}
for a, b in zip(g0[m], g1[m]):
    pairs[(names[a], names[b])] = pairs.get((names[a], names[b]), 0) + 1
print(sorted(pairs.items(), key=lambda kv: -kv[1]))
# was Mario's previous action an A action (A held) at those changed decisions?
hasA = np.isin(act, [2, 4, 5, 7, 9])
prevA = np.r_[False, hasA[:-1]]
print("fraction of changed decisions where previous action had A:", prevA[m].mean())
