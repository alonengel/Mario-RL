"""'Pit further ahead' features: conv3 bottom-row cells (6,6) [map cols 10-14] and (6,7) [cols 12-15].
For each channel: P(active | a pit column is inside the cell's view in the newest map) vs P(active | no pit anywhere near),
split by whether the picture is scrolling.  Pool of calls 0-5 rebuilt with pit positions."""
import sys, os
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
if not os.path.exists("work/pool6.npz") or len(sys.argv) > 1:
    w = load_w(); C3, SS, EP, XX, HH, QQ, CALL = [], [], [], [], [], [], []
    for call in (3, 4, 5, 6):
        t, r = load_trace(call); d = describe_all(t)
        s, valid = stacks(t)
        keep = np.flatnonzero(valid & (t["step"] < 450) & (d["mr"] >= 0))
        c3, _ = feats(w, s[keep])
        C3.append(c3[:, :, 4:7, :].astype(np.float16)); SS.append(s[keep]); XX.append(t["x_before"][keep]); QQ.append(t["q"][keep]); CALL.append(np.full(len(keep), call))
    np.savez_compressed("work/pool6.npz", c3low=np.concatenate(C3), S=np.concatenate(SS), x=np.concatenate(XX), q=np.concatenate(QQ), call=np.concatenate(CALL))
z = np.load("work/pool6.npz"); c3low, S, X = z["c3low"].astype(np.float32), z["S"], z["x"]
N = len(S)
P = S[:, 3]
pitcol = (P[:, 11, :] == 0) & (P[:, 12, :] == 0)             # (N,16) pit columns in the newest map
pitany = ((S[:, :, 11, :] == 0) & (S[:, :, 12, :] == 0)).any(1)
moving = ~((S[:, 0] == S[:, 3]).all(axis=(1, 2)) & (S[:, 2] == S[:, 3]).all(axis=(1, 2)))
tau = 0.3
for C, (lo, hi) in ((7, (12, 15)), (6, (10, 14)), (5, (8, 12))):
    inview = pitcol[:, lo:hi + 1].any(1)
    none = ~pitany[:, max(0, lo - 2):].any(1)
    a = c3low[:, :, 2, C] > tau                           # row R=6 is index 2 of the stored rows 4..6
    pg = a[inview & moving].mean(0); pn = a[none & moving].mean(0); ps = a[inview & ~moving].mean(0) if (inview & ~moving).sum() else np.zeros(64)
    o = np.argsort(-(pg - 3 * pn))[:12]
    print(f"\ncell (6,{C}) cols {lo}-{hi}: pit in view & scrolling n={int((inview & moving).sum())}, no pit & scrolling n={int((none & moving).sum())}, pit in view & static n={int((inview & ~moving).sum())}")
    for k in o:
        print(f"   ch {k:2d}: P(active | pit, scrolling) {pg[k]:.2f}   P(active | no pit) {pn[k]:.3f}   P(active | pit, static) {ps[k]:.2f}   mean act with pit {c3low[inview & moving, k, 2, C].mean():.2f}")
    top = o[:6]
    union = a[:, top].any(1)
    print(f"   union of the first 6: pit&scrolling {union[inview & moving].mean():.2f}, no pit {union[none & moving].mean():.3f}, pit&static {union[inview & ~moving].mean() if (inview & ~moving).sum() else 0:.2f}")
