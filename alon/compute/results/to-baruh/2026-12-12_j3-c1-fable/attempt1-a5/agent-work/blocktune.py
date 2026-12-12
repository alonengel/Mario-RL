"""Conv3 channels tuned to low blocks (bricks / ?-blocks 4 tiles above the ground).
Block positions come from the level layout and Mario's tracked screen column.
python work/blocktune.py CALL            -> ranking for grid rows 3..5
python work/blocktune.py CALL ch r       -> tuning of one channel/row vs block left column"""
import sys
import numpy as np
LOW = [256, 320, 336, 352, 368, 384, 1232, 1248, 1264, 1504, 1600, 1616, 1696, 1744, 1792, 1888, 2064, 2080]
call = sys.argv[1]
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
F4 = Fz["feat"].astype(np.float32).reshape(-1, 64, 7, 7)
valid = Fz["valid"]
P = np.load(f"work/pos_{call}.npz")
xb, ep = t["x_before"], t["episode"]
n = len(xb)
# smoothed Mario column: median of confident detections within +-15 decisions
m = np.full(n, 38.0)
conf = P["score"] > 0.85
for i in range(n):
    lo, hi = max(0, i - 15), min(n, i + 16)
    k = conf[lo:hi] & (ep[lo:hi] == ep[i])
    if k.sum() >= 3:
        m[i] = np.median(P["col"][lo:hi][k])
cols = m[:, None] + (np.array(LOW)[None, :] - xb[:, None]) * 84.0 / 256.0  # left col of every low block
vis = (cols > -5) & (cols < 84)
none = valid & ~vis.any(1) & (xb > 420) & (xb < 2000)
if len(sys.argv) == 2:
    for r in (3, 4, 5):
        res = []
        for ch in range(64):
            sc = []
            for c in range(1, 7):
                lo, hi = 8 * c + 12, 8 * c + 20  # block (5 wide) centred in the RF
                mm = valid & ((cols >= lo) & (cols <= hi)).any(1)
                fa = (F4[mm][:, ch, r, c] > 0.05).mean(); fb = (F4[none][:, ch, r, c] > 0.05).mean()
                sc.append((fa, fb, F4[mm][:, ch, r, c].mean()))
            res.append((np.mean([a - b for a, b, _ in sc]), ch, sc))
        res.sort(reverse=True)
        print(f"grid row {r}: channel: cols 1..6 frac active with a block centred / without any low block (mean act)")
        for s, ch, sc in res[:6]:
            print(f"  ch{ch:2d} {s:.2f}: " + " ".join(f"{a:.2f}/{b:.2f}({v:.2f})" for a, b, v in sc))
else:
    ch, r = int(sys.argv[2]), int(sys.argv[3])
    print(f"channel {ch} row {r}: mean activation per grid col by left col of the nearest block to that bin")
    for l0 in range(0, 80, 4):
        mm = valid & ((cols >= l0) & (cols < l0 + 4)).any(1)
        if mm.sum() < 5:
            continue
        print(f"  {l0:2d}-{l0 + 3:2d} {mm.sum():4d} " + " ".join(f"{v:5.2f}" for v in F4[mm][:, ch, r, :].mean(0)))
    print("  none: " + " ".join(f"{v:5.2f}" for v in (F4[none][:, ch, r, :] > 0.05).mean(0)))
