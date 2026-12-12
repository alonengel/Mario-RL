"""Tuning of gap channels at grid row R: mean activation vs. left edge column of the gap.
python work/pittune.py CALL ROW ch ch ...   (only frames with exactly one full gap of width W0..W1)"""
import sys
import numpy as np

call, R = sys.argv[1], int(sys.argv[2])
chs = [int(v) for v in sys.argv[3:]]
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
feat, valid = Fz["feat"].astype(np.float32).reshape(-1, 64, 7, 7), Fz["valid"]
Pz = np.load(f"work/pit_{call}.npz")
left, right = Pz["left"], Pz["right"]
width = right - left + 1
for (w0, w1, name) in ((8, 10, "pit 1 (2 blocks)"), (13, 15, "pit 2 (3 blocks)")):
    ok = valid & (left >= 0) & (width >= w0) & (width <= w1)
    print(f"=== {name}: {ok.sum()} frames; table = mean activation at grid cols 0..6, by left edge col of the gap")
    for ch in chs:
        print(f"channel {ch}")
        print("  left   n   " + " ".join(f"  c{c}  " for c in range(7)))
        for l0 in range(0, 76, 3):
            m = ok & (left >= l0) & (left < l0 + 3)
            if m.sum() < 3:
                continue
            a = feat[m][:, ch, R, :].mean(0)
            print(f"  {l0:2d}-{l0 + 2:2d} {m.sum():3d}  " + " ".join(f"{v:6.2f}" for v in a))
