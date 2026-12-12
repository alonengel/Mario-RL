import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = int(sys.argv[1])
t = np.load(f"log/calls/{call:03d}/trace.npz"); f = np.load(f"work/feats_{call:03d}.npz")
X = f["feats"].astype(np.float32); ep, xb, act, st = t["episode"], t["x_before"], t["action"], t["step"]
d = t["q"][:, 1] - t["q"][:, 0]
# long stuck segments
segs = []
i = 0; N = len(ep)
while i < N:
    j = i
    while j + 1 < N and ep[j+1] == ep[i] and xb[j+1] == xb[i]: j += 1
    if j - i >= 30: segs.append((i, j))
    i = j + 1
print("segments:", [(int(ep[a]), int(xb[a]), b - a + 1) for a, b in segs])
tot = np.zeros(3136); 
for a, b in segs:
    tot += X[a+4:b+1].std(0)
order = np.argsort(-tot)[:14]
for i in order:
    print(f"feat ch{i//49}[{(i%49)//7},{i%7}] summed std {tot[i]:.2f}")
a, b = segs[0]
print("segment 0: ep", ep[a], "x", xb[a], "steps", st[a], "-", st[b])
for i in order[:8]:
    print(f"ch{i//49}[{(i%49)//7},{i%7}]: " + " ".join(f"{v:.1f}" for v in X[a+4:a+44, i]))
print("act   : " + "   ".join(str(v) for v in act[a+4:a+44]))
print("d     : " + " ".join(f"{v:+.1f}" for v in d[a+4:a+44]))
