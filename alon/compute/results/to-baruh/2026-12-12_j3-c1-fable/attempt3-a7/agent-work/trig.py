import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = int(sys.argv[1]); x0 = int(sys.argv[2]); x1 = int(sys.argv[3]); eps = [int(e) for e in sys.argv[4:]]
t = np.load(f"log/calls/{call:03d}/trace.npz"); w = dict(np.load(f"log/calls/{call:03d}/weights.npz"))
dW = (w["9.weight"][1] - w["9.weight"][0]).astype(np.float64)
ep, xb, H = t["episode"], t["x_before"], t["hidden"].astype(np.float64); d = t["q"][:, 1] - t["q"][:, 0]
for e in eps:
    m = np.where((ep == e) & (xb >= x0) & (xb <= x1))[0]
    C = H[m] * dW
    var = C.max(0) - C.min(0)
    top = np.argsort(-var)[:12]
    print(f"--- ep {e}: x " + " ".join(f"{xb[i]:6d}" for i in m))
    print("        d " + " ".join(f"{d[i]:+6.2f}" for i in m))
    for h in top:
        print(f"  u{h:3d} ({dW[h]:+.2f}) " + " ".join(f"{C[j, h]:+6.2f}" for j in range(len(m))))
    rest = C.sum(1) - C[:, top].sum(1)
    print("   rest      " + " ".join(f"{v:+6.2f}" for v in rest))
