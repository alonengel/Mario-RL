import numpy as np, sys
sys.path.insert(0, "work")
from common import *
call = sys.argv[1]
t, r = load_trace(call)
ep, x, a, rnd = t["episode"], t["x_before"], t["action"], t["random"]
HOLD = np.array([0,0,1,0,1,1,0,1,0,1,0,0], bool)
runs = []
for e in range(30):
    idx = np.flatnonzero(ep == e)
    h = HOLD[a[idx]]
    k = 0
    while k < len(idx):
        if h[k]:
            j = k
            while j < len(idx) and h[j]: j += 1
            runs.append((e, idx[k], j - k, x[idx[k]], x[idx[j - 1]], j == len(idx)))
            k = j
        else:
            k += 1
L = np.array([r_[2] for r_ in runs])
print("A-hold runs:", len(runs), "length pct 50/75/90/99:", np.percentile(L, [50, 75, 90, 99]))
print("runs >= 12 that end the episode (death while holding A):", sum(1 for r_ in runs if r_[2] >= 12 and r_[5]))
print("all runs ending the episode, by length:", sorted([r_[2] for r_ in runs if r_[5]]))
for r_ in runs:
    if r_[5]:
        print(f"  ep {r_[0]:2d} run len {r_[2]:3d} from x={r_[3]} to x={r_[4]}")
