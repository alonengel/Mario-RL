"""Per-frame values of chosen conv features in an x window, sorted by x.
python work/slice.py CALL X0 X1 "ch,r,c ch,r,c ..." """
import sys
import numpy as np
call, x0, x1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
feats = [tuple(int(v) for v in s.split(",")) for s in sys.argv[4].split()]
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
F4 = Fz["feat"].reshape(-1, 64, 7, 7)
P = np.load(f"work/pos_{call}.npz")
xb, q, ep, act, rnd = t["x_before"], t["q"], t["episode"], t["action"], t["random"]
dq = q[:, 1] - q[:, 0]
idx = np.flatnonzero(Fz["valid"] & (xb >= x0) & (xb <= x1))
idx = idx[np.argsort(xb[idx], kind="stable")]
print("    x  ep col row |" + " ".join(f"ch{c}[{r},{k}]".rjust(9) for c, r, k in feats) + " |    dq act")
for i in idx:
    print(f"{xb[i]:5d} {ep[i]:3d} {P['col'][i]:3d} {P['row'][i]:3d} |" + " ".join(f"{float(F4[i, c, r, k]):9.2f}" for c, r, k in feats)
          + f" | {dq[i]:5.2f}  {act[i]}{'R' if rnd[i] else ''}")
