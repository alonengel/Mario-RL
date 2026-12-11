"""Exact offline effect of an edited network on the recorded decisions of a call (first divergence is exact)."""
import sys, numpy as np
sys.path.insert(0, "<packet>/work")
from contrib import load
call, path = sys.argv[1], sys.argv[2]
t = load(call)
z = np.load(f"<packet>/work/feats_{call}.npz"); idx, Fm = z["idx"], z["feats"]
W = dict(np.load(path))
h = np.maximum(Fm @ W["7.weight"].T + W["7.bias"], 0)
q = h @ W["9.weight"].T + W["9.bias"]
dq_new = q[:, 1] - q[:, 0]
dq_old = t["dq"][idx]
x = t["x_before"][idx]; ep = t["episode"][idx]; prev = t["prev"][idx]
nr = ~t["random"][idx].astype(bool)
flip = nr & ((dq_old > 0) != (dq_new > 0))
print(f"rebuilt decisions {len(idx)}, flips {flip.sum()}  (0->1 {(flip & (dq_old<=0)).sum()}, 1->0 {(flip & (dq_old>0)).sum()})")
lo = int(sys.argv[3]) if len(sys.argv) > 3 else 0; hi = int(sys.argv[4]) if len(sys.argv) > 4 else 99999
for i in np.flatnonzero(flip & (x >= lo) & (x <= hi)):
    print(f"  ep{ep[i]:2d} x{x[i]:5d} prev{prev[i]} dQ {dq_old[i]:+.2f} -> {dq_new[i]:+.2f}")
# first divergence per episode
print("first divergence per episode:")
for e in np.unique(ep):
    m = np.flatnonzero(flip & (ep == e))
    if m.size:
        i = m[0]
        print(f"  ep{e:2d} at x{x[i]} prev{prev[i]} {int(dq_old[i]>0)}->{int(dq_new[i]>0)}")
