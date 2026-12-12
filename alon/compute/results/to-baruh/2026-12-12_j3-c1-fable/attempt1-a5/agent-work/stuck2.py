"""Time series inside one stall: python work/stuck2.py CALL EP X [n]"""
import sys
import numpy as np
call, e, x = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
nshow = int(sys.argv[4]) if len(sys.argv) > 4 else 40
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
w = dict(np.load(f"log/calls/{call}/weights.npz"))
d9 = w["9.weight"][1] - w["9.weight"][0]
ep, xb, q, act, rnd = t["episode"], t["x_before"], t["q"], t["action"], t["random"]
dq = q[:, 1] - q[:, 0]
idx = np.flatnonzero((ep == e) & (xb == x))
idx = idx[2:2 + nshow]
f = Fz["feat"][idx].astype(np.float32)
H = t["hidden"][idx].astype(np.float32)
sd = f.std(0)
top = np.argsort(-sd)[:8]
print("features: " + " ".join(f"ch{k // 49}[{k % 49 // 7},{k % 7}]" for k in top))
C = H * d9[None]
hs = C.std(0)
hu = np.argsort(-hs)[:8]
print("hidden units (contribution to dq): " + " ".join(f"{u}(d9 {d9[u]:.2f})" for u in hu))
print("step a   dq  | " + " ".join(f"f{j}".rjust(5) for j in range(len(top))) + " | " + " ".join(f"{u}".rjust(6) for u in hu))
for n, i in enumerate(idx):
    print(f"{t['step'][i]:4d} {act[i]}{'R' if rnd[i] else ' '} {dq[i]:5.2f} | " + " ".join(f"{f[n, k]:5.2f}" for k in top) + " | " + " ".join(f"{C[n, u]:6.2f}" for u in hu))
