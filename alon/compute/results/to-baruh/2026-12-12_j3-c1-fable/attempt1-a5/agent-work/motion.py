"""Look for conv3 channels that tell 'Mario is falling' from 'rising' and 'walking'.
State labels come from the Mario tracker (row change between consecutive decisions)."""
import sys
import numpy as np
call = sys.argv[1] if len(sys.argv) > 1 else "000"
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
P = np.load(f"work/pos_{call}.npz")
feat = Fz["feat"].astype(np.float32).reshape(-1, 64, 7, 7)
valid = Fz["valid"]
ep = t["episode"]
row, col, air, sc = P["row"], P["col"], P["air"], P["score"]
n = len(ep)
prev_ok = np.zeros(n, bool)
prev_ok[1:] = (ep[1:] == ep[:-1]) & (sc[1:] > 0.8) & (sc[:-1] > 0.8)
drow = np.zeros(n)
drow[1:] = row[1:] - row[:-1]
fall = valid & prev_ok & air & (drow >= 3) & (row < 64)
rise = valid & prev_ok & air & (drow <= -2)
apex = valid & prev_ok & air & (np.abs(drow) <= 1) & (row < 60)
walk = valid & ~air & (sc > 0.8)
np.savez(f"work/state_{call}.npz", fall=fall, rise=rise, apex=apex, walk=walk, drow=drow)
print("fall", fall.sum(), "rise", rise.sum(), "apex", apex.sum(), "walk", walk.sum())
# channel summary over the grid columns where Mario is (1..4), all rows
A = feat[:, :, :, 1:5].sum((2, 3))  # (n, 64)
mf, mr, ma, mw = A[fall].mean(0), A[rise].mean(0), A[apex].mean(0), A[walk].mean(0)
sd = A[valid].std(0) + 1e-3
score = (mf - np.maximum(np.maximum(mr, ma), mw)) / sd
print("channels most specific to FALL (sum over grid cols 1-4, all rows):")
print("  ch   fall   rise   apex   walk   | frac>0.1: fall rise apex walk")
for ch in np.argsort(-score)[:12]:
    print(f"  {ch:2d}  {mf[ch]:5.2f}  {mr[ch]:5.2f}  {ma[ch]:5.2f}  {mw[ch]:5.2f}   | "
          f"{(A[fall][:, ch] > 0.1).mean():.2f} {(A[rise][:, ch] > 0.1).mean():.2f} {(A[apex][:, ch] > 0.1).mean():.2f} {(A[walk][:, ch] > 0.1).mean():.2f}")
score = (mr - np.maximum(np.maximum(mf, ma), mw)) / sd
print("channels most specific to RISE:")
for ch in np.argsort(-score)[:8]:
    print(f"  {ch:2d}  {mf[ch]:5.2f}  {mr[ch]:5.2f}  {ma[ch]:5.2f}  {mw[ch]:5.2f}   | "
          f"{(A[fall][:, ch] > 0.1).mean():.2f} {(A[rise][:, ch] > 0.1).mean():.2f} {(A[apex][:, ch] > 0.1).mean():.2f} {(A[walk][:, ch] > 0.1).mean():.2f}")
