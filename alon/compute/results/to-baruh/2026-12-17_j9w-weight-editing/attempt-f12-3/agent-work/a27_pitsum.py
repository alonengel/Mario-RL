"""Where is J = pre298 + pre20 above a threshold, over all recorded states?  Statistics only."""
import sys
import numpy as np
from lib import load_call, load_w, stacks, feats, ACT

np.set_printoptions(precision=1, suppress=True, linewidth=250)
thr = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0
w = load_w()
W7, b7 = w["7.weight"].astype(np.float64), w["7.bias"].astype(np.float64)
tot = 0
for call in (0, 1, 2, 3):
    tr, res = load_call(call)
    idx, st = stacks(tr)
    f = feats(w, st).astype(np.float64)
    p298 = f @ W7[298] + b7[298]
    p20 = f @ W7[20] + b7[20]
    J = p298 + p20
    np.save(f"work/J_call{call}.npy", np.stack([p298, p20]))
    x = tr["x_before"][idx].astype(int)
    q = tr["q"][idx].astype(np.float64)
    a = tr["action"][idx]
    ep = tr["episode"][idx]
    m = J > thr
    tot += m.sum()
    print(f"call {call}: states {len(J)}, J > {thr}: {m.sum()}; by x (0-50,50-110,110-1000,1000-1090,1090-1160,1160-1330,1330-1460,1460+):",
          np.histogram(x[m], bins=[0, 50, 110, 1000, 1090, 1160, 1330, 1460, 9000])[0])
    for lo, hi in ((0, 50), (50, 110), (110, 1000), (1160, 1330), (1460, 9000)):
        k = m & (x >= lo) & (x < hi)
        if k.sum():
            print(f"    x in [{lo},{hi}): J max {J[k].max():.1f}, values:", np.round(np.sort(J[k])[-8:], 1), " x:", x[k][np.argsort(J[k])[-8:]])
