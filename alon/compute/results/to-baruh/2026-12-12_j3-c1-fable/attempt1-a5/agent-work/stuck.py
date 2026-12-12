"""Find stalls (x unchanged for >= K decisions) and show which conv3 features vary during a stall.
python work/stuck.py CALL [K]"""
import sys
import numpy as np
call = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 12
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
P = np.load(f"work/pos_{call}.npz")
feat = Fz["feat"]
ep, xb, q, act, rnd = t["episode"], t["x_before"], t["q"], t["action"], t["random"]
dq = q[:, 1] - q[:, 0]
n = len(ep)
runs = []
i = 0
while i < n:
    j = i
    while j + 1 < n and ep[j + 1] == ep[i] and xb[j + 1] == xb[i]:
        j += 1
    if j - i + 1 >= K:
        runs.append((i, j))
    i = j + 1
print("stalls:", len(runs))
for (i, j) in runs:
    seg = slice(i + 2, j + 1)  # skip the arrival
    f = feat[seg].astype(np.float32)
    sd = f.std(0)
    top = np.argsort(-sd)[:6]
    print(f"ep {ep[i]:2d} x {xb[i]:4d} len {j - i + 1:3d} mario col {int(np.median(P['col'][seg]))} act1 frac {act[seg].mean():.2f} dq mean {dq[seg].mean():5.2f} sd {dq[seg].std():.2f} | varying feats: "
          + " ".join(f"ch{k // 49}[{k % 49 // 7},{k % 7}]:{sd[k]:.2f}" for k in top))
