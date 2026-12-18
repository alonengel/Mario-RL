"""Which conv features (channel, row, col of the 7x7 map) follow the blinking coin icon of the status bar?
Statistics only: mean feature value per coin phase, over all decisions of the baseline trace."""
import sys
import numpy as np
from lib import load_call, load_w, stacks, feats, ACT

np.set_printoptions(precision=2, suppress=True, linewidth=250)
call = int(sys.argv[1])
tr, res = load_call(call)
w = load_w()
idx, st = stacks(tr)
f = feats(w, st)  # (N, 3136)
np.save("work/feats_call%d.npy" % call, f.astype(np.float32))
np.save("work/feats_idx_call%d.npy" % call, idx)
coin = st[:, :, 9, 29].astype(int)  # coin pixel in each of the 4 frames (oldest..newest)
lvl = np.digitize(coin, [95, 140])  # 0 dark, 1 mid, 2 bright
print("coin level counts in the newest frame (dark, mid, bright):", np.bincount(lvl[:, 3], minlength=3))
new_dark = lvl[:, 3] == 0
all_bright = (lvl == 2).all(1)
any_dark = (lvl == 0).any(1)
print("newest dark:", new_dark.sum(), " all 4 bright:", all_bright.sum(), " any dark:", any_dark.sum(), " of", len(lvl))
F = f.reshape(-1, 64, 7, 7)
# separation between 'newest frame dark' and 'newest frame bright'
A, B = F[new_dark], F[lvl[:, 3] == 2]
d = (A.mean(0) - B.mean(0)) / (0.5 * (A.std(0) + B.std(0)) + 1e-3)
order = np.argsort(-np.abs(d).ravel())[:25]
print("\nfeatures that differ most between newest-dark and newest-bright (channel,row,col): d', mean dark, mean bright, sd dark, sd bright, min dark, max bright, q01 dark, q99 bright")
for o in order:
    c, r, k = np.unravel_index(o, d.shape)
    a_, b_ = A[:, c, r, k], B[:, c, r, k]
    print(f"  ({c:2d},{r},{k}) d'={d[c, r, k]:6.2f} dark {a_.mean():6.3f} bright {b_.mean():6.3f} sd {a_.std():.3f}/{b_.std():.3f} "
          f"min_dark {a_.min():.3f} max_bright {b_.max():.3f} q01dark {np.quantile(a_, 0.01):.3f} q99bright {np.quantile(b_, 0.99):.3f}")
