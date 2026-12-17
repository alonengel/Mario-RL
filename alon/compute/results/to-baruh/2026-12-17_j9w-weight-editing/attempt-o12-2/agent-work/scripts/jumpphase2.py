"""Mean hidden activation by decisions since jump start, A held for >= K decisions (no movement filter).
Also prints the same units' mean in 'ground running' decisions: non-A action, previous 3 actions non-A, dx >= 8.
python jumpphase2.py CALLDIR[,CALLDIR] K units(comma)"""
import sys

import numpy as np

HAS_A = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
calls = sys.argv[1].split(",")
K = int(sys.argv[2])
units = [int(s) for s in sys.argv[3].split(",")]
rowsM, ground = [], []
for d in calls:
    t = np.load(f"{d}/trace.npz")
    ep, act, H, xb = t["episode"], t["action"], t["hidden"].astype(np.float32), t["x_before"]
    n = len(ep)
    for s in range(1, n - K):
        if ep[s] != ep[s - 1] or not HAS_A[act[s]] or HAS_A[act[s - 1]]:
            continue
        if all(ep[j] == ep[s] and HAS_A[act[j]] for j in range(s, s + K)) and xb[s + K - 1] - xb[s] > 40:
            rowsM.append(H[s:s + K][:, units])
    for i in range(3, n - 1):
        if all(ep[j] == ep[i] for j in range(i - 3, i + 2)) and not any(HAS_A[act[j]] for j in range(i - 3, i + 1)) \
                and xb[i + 1] - xb[i] >= 8:
            ground.append(H[i, units])
M = np.mean(rowsM, axis=0)
G = np.mean(ground, axis=0)
print(f"jumps with A held {K} decisions and moving right >40px: {len(rowsM)}; 'ground running' decisions: {len(ground)}")
print("unit  " + " ".join(f"{k:5d}" for k in range(K)) + " | ground")
for j, h in enumerate(units):
    print(f"h{h:<4d}" + " ".join(f"{v:5.1f}" for v in M[:, j]) + f" | {G[j]:5.1f}")
