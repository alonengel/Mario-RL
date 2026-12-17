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
m = np.flatnonzero((g0 != g1) & (q0.max(1) >= 20) & (g0 == 3))
for i in m:
    j = np.flatnonzero((ep == ep[i]) & (st >= st[i] - 3) & (st <= st[i] + 3))
    print(f"ep {ep[i]} step {st[i]} x {xb[i]} maxQ {q0[i].max():.1f} h349 {H[i,349]:.1f}  context actions:",
          " ".join(f"{st[k]}:{names[act[k]]}{'*' if rnd[k] else ''}" for k in j))
