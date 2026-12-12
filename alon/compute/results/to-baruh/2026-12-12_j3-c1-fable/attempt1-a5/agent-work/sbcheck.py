"""Stall-breaker check: for every recorded stall (x unchanged >= 10 decisions) show how often
s = ch25[6,3] + ch8[5,4] exceeds a threshold, the longest run above it, and the native dq there.
python work/sbcheck.py CALL th1 th2 ..."""
import sys
import numpy as np
call = sys.argv[1]
ths = [float(v) for v in sys.argv[2:]]
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
F4 = Fz["feat"].reshape(-1, 64, 7, 7)
P = np.load(f"work/pos_{call}.npz")
ep, xb, q = t["episode"], t["x_before"], t["q"]
dq = q[:, 1] - q[:, 0]
s = F4[:, 25, 6, 3].astype(np.float32) + F4[:, 8, 5, 4].astype(np.float32)
valid = Fz["valid"]
n = len(ep)
i = 0
print(" ep    x  len col | s: min  med  max | " + " | ".join(f"th {th}: frac, longest run" for th in ths) + " | native dq med")
while i < n:
    j = i
    while j + 1 < n and ep[j + 1] == ep[i] and xb[j + 1] == xb[i]:
        j += 1
    if j - i + 1 >= 10:
        seg = np.arange(i + 2, j + 1)
        v = s[seg]
        out = []
        for th in ths:
            a = v > th
            run = best = 0
            for b in a:
                run = run + 1 if b else 0
                best = max(best, run)
            out.append(f"{a.mean():.2f}, {best:3d}")
        print(f"{ep[i]:3d} {xb[i]:5d} {j - i + 1:4d} {int(np.median(P['col'][seg])):3d} |   {v.min():4.1f} {np.median(v):4.1f} {v.max():4.1f} | " + " | ".join(out) + f" | {np.median(dq[seg]):5.2f}")
    i = j + 1
mv = valid & (np.r_[0, np.diff(xb)] >= 5)
print("moving frames:", mv.sum(), " with s above thresholds:", [(th, int((s[mv] > th).sum())) for th in ths])
