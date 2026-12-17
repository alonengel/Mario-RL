"""Step 1: 'stuck at a tall pipe -> push right and jump' detector in dead hidden unit 177.

unit 177 := relu(z349 - 9), where z349 = 7.weight[349] . feat + 7.bias[349] is the pre-activation of the network's own
strongest stuck-at-pipe unit. Its output goes only to Q[R+A+B] with weight +2.5.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from edit_util import ROOT, load, save

w = load()  # base.npz
D, SRC, T, K = 177, 349, 9.0, 2.5

# check that D is dead in the baseline trace and in the recomputed features
H = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")["hidden"]
feat = np.load(ROOT / "work" / "cache" / "feat000.npz")["feat"].astype(np.float32)
pre = feat @ w["7.weight"][D] + w["7.bias"][D]
assert H[:, D].max() == 0 and pre.max() < 0, (H[:, D].max(), pre.max())
print(f"unit {D}: never active in call 000 (max pre-activation {pre.max():.2f})")

w["7.weight"][D, :] = w["7.weight"][SRC, :]
w["7.bias"][D] = np.float32(w["7.bias"][SRC] - T)
w["9.weight"][:, D] = 0.0
w["9.weight"][4, D] = np.float32(K)  # action 4 = R+A+B
save(w, ROOT / "work" / "try1.npz")

z = feat @ w["7.weight"][SRC] + w["7.bias"][SRC]
h = np.maximum(z - T, 0)
q = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")["q"]
mq = q.max(1)
for name, m in (("stuck maxQ<5", mq < 5), ("mid 5-40", (mq >= 5) & (mq <= 40)), ("normal >40", mq > 40)):
    print(f"{name:14s} new unit active in {100 * (h[m] > 0).mean():5.1f}% (mean {h[m].mean():.2f}, max {h[m].max():.2f})")
