"""Real-data test of cell-local 'moved down' and 'moved up' detectors built from a few conv3 channels.
local score at a cell = sum of the chosen channels at that cell; state score = max over cells."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=3, suppress=True)
z = np.load("work/c3_base.npz"); c3, rows, keepidx = z["c3"], z["rows"], z["keep"]
L = np.load("work/labels_base.npz")
fall, rise, sg, sa, ok = L["fall"], L["rise"], L["sg"], L["sa"], L["ok"]
near = np.load("work/near_base.npy")

def auc(a, b):
    x = np.concatenate([a, b]); o = np.argsort(x, kind="mergesort"); rk = np.empty(len(x)); xs = x[o]; n = len(xs)
    bounds = np.flatnonzero(np.diff(xs) != 0) + 1
    starts = np.concatenate([[0], bounds]); ends = np.concatenate([bounds, [n]])
    for s_, e_ in zip(starts, ends):
        rk[o[s_:e_]] = 0.5 * (s_ + e_ - 1) + 1
    return (rk[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))

def test(name, chans, pos, th_list=(0.5, 1, 1.5, 2, 3, 4)):
    loc = c3[:, chans].sum(1)                 # (N,7,8)
    mx = loc.max(axis=(1, 2))
    print(f"\n== {name}: channels {chans}")
    print(f"   AUC (state max) {['fall','rise'][pos]} vs rest: {auc(mx[[fall, rise][pos]], mx[ok & ~[fall, rise][pos]]):.3f}")
    farloc = loc[~near]
    print(f"   local score where Mario is far: pct 50/90/99/99.9 = {np.percentile(farloc, [50, 90, 99, 99.9])}")
    for th in th_list:
        s = np.maximum(loc - th, 0).sum(axis=(1, 2))      # sum over cells of ReLU(local - th)  == what a bank of units would output in total
        print(f"   th {th:3.1f}: frac states with bank>0: fall {(s[fall] > 0).mean():.3f} rise {(s[rise] > 0).mean():.3f} still-ground {(s[sg] > 0).mean():.3f} still-air {(s[sa] > 0).mean():.3f}"
              f" | mean bank output: fall {s[fall].mean():.2f} rise {s[rise].mean():.2f} still-ground {s[sg].mean():.2f} still-air {s[sa].mean():.2f}")

test("DOWN a", [8, 26, 61], 0)
test("DOWN b", [8, 61], 0)
test("DOWN c", [8, 26, 61, 63, 46, 55, 35], 0)
test("DOWN d", [61, 63, 46, 35], 0)
test("UP a", [38, 7], 1)
test("UP b", [38, 7, 0, 27], 1)
