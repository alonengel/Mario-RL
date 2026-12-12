"""Conv3 features that tell a STALLED Mario (picture not scrolling for the whole 4-picture stack)
from a moving one.  python work/static.py CALL"""
import sys
import numpy as np
call = sys.argv[1]
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
feat = Fz["feat"].astype(np.float32)
valid = Fz["valid"]
ep, xb = t["episode"], t["x_before"]
n = len(ep)
dx = np.zeros(n)
dx[3:] = xb[3:] - xb[:-3]
same = np.zeros(n, bool)
same[3:] = ep[3:] == ep[:-3]
stall = valid & same & (dx == 0)
move = valid & same & (dx >= 18)
print("stall frames", stall.sum(), "moving frames", move.sum())
np.savez(f"work/stall_{call}.npz", stall=stall, move=move)
ms, mm = feat[stall].mean(0), feat[move].mean(0)
# features that are reliably ON when moving and OFF when stalled
on_m = (feat[move] > 0.1).mean(0)
on_s = (feat[stall] > 0.1).mean(0)
print("features ON while moving, OFF while stalled (frac on: move / stall; mean: move / stall; 5% quantile while moving)")
sc = on_m - on_s
for k in np.argsort(-sc)[:25]:
    print(f"  ch{k // 49}[{k % 49 // 7},{k % 7}]  on {on_m[k]:.2f} / {on_s[k]:.2f}   mean {mm[k]:.2f} / {ms[k]:.2f}   q05 moving {np.quantile(feat[move][:, k], 0.05):.2f}  max stalled {feat[stall][:, k].max():.2f}")
print("features ON while stalled, OFF while moving")
for k in np.argsort(sc)[:15]:
    print(f"  ch{k // 49}[{k % 49 // 7},{k % 7}]  on {on_m[k]:.2f} / {on_s[k]:.2f}   mean {mm[k]:.2f} / {ms[k]:.2f}")
# per channel, summed over the ground row (row 6)
F4 = feat.reshape(-1, 64, 7, 7)
for r in (6, 5):
    A = F4[:, :, r, :].sum(2)
    a_m, a_s = A[move], A[stall]
    print(f"channel sums over grid row {r}: channels with highest (q05 moving - q95 stalled)")
    gap = np.quantile(a_m, 0.05, axis=0) - np.quantile(a_s, 0.95, axis=0)
    for ch in np.argsort(-gap)[:8]:
        print(f"  ch{ch}: moving q05 {np.quantile(a_m[:, ch], 0.05):.2f} median {np.median(a_m[:, ch]):.2f} | stalled q95 {np.quantile(a_s[:, ch], 0.95):.2f} max {a_s[:, ch].max():.2f} median {np.median(a_s[:, ch]):.2f}")
