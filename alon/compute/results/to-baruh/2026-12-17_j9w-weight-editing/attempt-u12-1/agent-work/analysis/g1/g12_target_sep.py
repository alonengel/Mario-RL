"""Statistics only. Can any unit (via a thresholded copy relu(pre_u - t)) single out
  FALL : greedy-A decisions while falling at x 234-270 in the first-Goomba zone (the harmful presses), or
  LAND1: the first on-ground decision after an A-held landing at x 250-300 (where one release would allow a jump),
from the rows where a non-A push would do harm:
  KEEP : every other row whose greedy action holds A (jump starts, A holds; both calls), plus for LAND1 the
         2nd/3rd on-ground decisions of the same A-held landings (they must press A).
For each unit: fraction of TARGET rows with pre above the KEEP maximum / above the KEEP 99.5th percentile.
Usage: python work/analysis/g1/g12_target_sep.py FALL|LAND1"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g1lib import load_call_data, HA  # noqa: E402

which = sys.argv[1]
P, T, K = [], [], []
for call in (0, 1):
    d = load_call_data(call)
    x = d["x_before"]
    gA = HA[d["g1"]]
    g = d["on_ground"].astype(bool)
    ep = d["episode"]
    n = len(x)
    if which == "FALL":
        t = d["descending"].astype(bool) & gA & (x >= 234) & (x <= 270)
        k = gA & ~t
    else:
        t = np.zeros(n, bool)
        k2 = np.zeros(n, bool)
        for i in range(1, n):
            if ep[i] == ep[i - 1] and g[i] and not g[i - 1] and d["a_held_prev"][i] == 1 and 250 <= x[i] <= 300:
                t[i] = True
                for j in (i + 1, i + 2):
                    if j < n and ep[j] == ep[i] and g[j]:
                        k2[j] = True
        k = (gA & ~t) | k2
    if call == 1:   # rows identical to call 0 before divergence would double-count targets; keep only new ones
        pass
    P.append(d["pre"]); T.append(t); K.append(k)
P = np.concatenate(P); T = np.concatenate(T); K = np.concatenate(K)
print(f"{which}: target rows {T.sum()} (both calls, duplicates included), keep rows {K.sum()}")
out = []
for u in range(512):
    if P[:, u].max() <= 0:
        continue
    km, k995 = P[K, u].max(), np.quantile(P[K, u], 0.995)
    out.append((u, (P[T, u] > km).mean(), (P[T, u] > k995).mean(), km, k995, np.median(P[T, u])))
out.sort(key=lambda r: (-r[1], -r[2]))
print(" unit | frac > keep max | frac > keep q99.5 | keep max | keep q99.5 | target median")
for r in out[:15]:
    print(f" {r[0]:4d} | {r[1]:.3f} | {r[2]:.3f} | {r[3]:7.2f} | {r[4]:7.2f} | {r[5]:7.2f}")
