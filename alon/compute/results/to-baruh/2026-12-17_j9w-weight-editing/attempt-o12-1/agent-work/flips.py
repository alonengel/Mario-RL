import numpy as np, sys
sys.path.insert(0, "work")
from common import *
call, path = sys.argv[1], sys.argv[2]
t, r = load_trace(call)
w0 = dict(np.load(f"log/calls/{call}/weights.npz")); w1 = dict(np.load(path))
F = np.load(f"work/F_{call}.npy"); ok = np.load(f"work/ok_{call}.npy")
Q0, H0 = head(w0, F); Q1, _ = head(w1, F)
a0, a1 = Q0.argmax(1), Q1.argmax(1)
HOLD = np.array([0,0,1,0,1,1,0,1,0,1,0,0], bool)
RIGHT = np.array([0,1,1,1,1,0,0,0,0,0,0,0], bool)
LEFT = np.array([0,0,0,0,0,0,1,1,1,1,0,0], bool)
mq = Q0.max(1)
for lo, hi in [(-99, 5), (5, 15), (15, 40), (40, 999)]:
    m = ok & (mq >= lo) & (mq < hi)
    hold2rel = m & HOLD[a0] & ~HOLD[a1]
    rel2hold = m & ~HOLD[a0] & HOLD[a1]
    toright = m & ~RIGHT[a0] & RIGHT[a1]
    fromright = m & RIGHT[a0] & ~RIGHT[a1]
    print(f"maxQ [{lo},{hi}): n={m.sum():5d} changed={(m & (a0 != a1)).sum():5d}  hold->release={hold2rel.sum():5d} release->hold={rel2hold.sum():5d}  ->right={toright.sum():5d} right->other={fromright.sum():4d}")
