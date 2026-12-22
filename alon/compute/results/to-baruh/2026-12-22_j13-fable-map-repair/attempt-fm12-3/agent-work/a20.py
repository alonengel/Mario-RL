"""Score candidate motion features on the REAL baseline states (factual), in Mario-relative coordinates,
together with their 'noise' rate at cells that have no Mario in the receptive field."""
import sys
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/c3_base.npz"); c3, rows, keepidx = z["c3"], z["rows"], z["keep"]
L = np.load("work/labels_base.npz"); fall, rise, sg, sa, ok = L["fall"], L["rise"], L["sg"], L["sa"], L["ok"]
near = np.load("work/near_base.npy"); far = ~near
t, _ = load_trace(0)
pics = t["picture"][keepidx]
N = len(c3)
mc = np.array([(np.argwhere(p == 3)[:, 1].max() if (p == 3).any() else -1) for p in pics]); mr = rows[:, 3]
tau = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
# noise per channel and conv3 row: P(act > tau | Mario far)
noise = np.zeros((64, 7))
for R in range(7):
    m = far[:, R, :]                                   # (N,8)
    noise[:, R] = ((c3[:, :, R, :] > tau) & m[:, None, :]).sum(axis=(0, 2)) / max(m.sum(), 1)
still = sg | sa
def rel_feature(k, dy, dx):
    """activation of channel k at the cell whose centre is Mario + (dy,dx); nan if not on the grid / wrong parity."""
    out = np.full(N, np.nan, np.float32)
    rr = mr + dy; cc = mc + dx
    good = ok & (rr % 2 == 0) & (cc % 2 == 0) & (rr >= 0) & (rr <= 12) & (cc >= 0) & (cc <= 14)
    idx = np.flatnonzero(good)
    out[idx] = c3[idx, k, rr[idx] // 2, cc[idx] // 2]
    return out
cands = {
 "FALL even,odd": [(61, -2, -1), (26, -2, -1), (38, -2, -1), (8, -2, -1), (12, -2, 1), (35, -2, -1), (21, -2, -1), (12, -2, -1), (23, -2, -1), (3, 2, -1), (45, -2, 1), (60, 0, 1)],
 "FALL odd,odd": [(63, -3, 1), (46, -3, 1), (8, -3, -1), (41, -1, 1), (55, -1, -1), (39, -1, -1), (13, -1, -1), (36, -3, 1), (55, -1, 1), (10, -1, -1)],
 "FALL even,even": [(41, -2, 0), (49, -2, 0), (20, -2, 0), (61, -2, 0), (47, -2, 0), (32, -2, 0), (62, -2, 0), (26, -2, -2), (8, -2, -2), (61, -2, -2)],
 "FALL odd,even": [(63, -3, 0), (55, -1, 0), (29, -3, 0), (39, -1, 0), (44, -1, 0), (18, -3, 0), (58, -3, 0)],
 "RISE even,odd": [(27, 2, -1), (58, 0, -1), (46, -2, -1), (15, 0, 1), (26, 2, -1), (38, 0, 1), (48, 2, -1), (29, 2, -1)],
 "RISE odd,odd": [(42, -1, -1), (0, -1, -1), (11, -1, -1), (11, -1, 1), (2, -1, -1), (53, -1, -1), (7, -1, 1), (37, -1, -1), (3, -1, -1)],
 "RISE even,even": [(41, -2, -2), (11, -2, 0), (11, 0, 0), (46, 0, 0), (27, 2, -2), (26, 2, -2), (48, 2, 0), (15, 0, 0)],
 "RISE odd,even": [(0, -1, -2), (0, -1, 0), (11, -1, 0), (53, -1, 0), (47, -1, -2), (42, -1, 0), (50, -1, 0)],
}
for name, lst in cands.items():
    print(f"\n{name}   (tau {tau})   frac>tau among real states of this parity: fall / rise / still-ground / still-air ; noise by conv3 row R=0..6")
    for k, dy, dx in lst:
        a = rel_feature(k, dy, dx); v = ~np.isnan(a)
        def f(m):
            m = m & v
            return (a[m] > tau).mean() if m.sum() else float("nan")
        print(f"  ch {k:2d} ({dy:+d},{dx:+d}) n={int(v.sum()):4d} | fall {f(fall):.2f} rise {f(rise):.2f} still-g {f(sg):.2f} still-a {f(sa):.2f} | noise {noise[k]}")
