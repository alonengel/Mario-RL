"""Max pre-activation of candidate carrier units under the current network over all recorded states (calls 0-2)."""
import numpy as np

from common import feats, net, pre

w = net("s2")
cands = [255, 3, 413, 344, 475, 158, 369, 33, 300, 401, 60, 61, 62]
mx = np.full(512, -1e9)
for c in (0, 1, 2):
    z = pre(w, feats(c)[0])
    mx = np.maximum(mx, z.max(0))
print("units never active in calls 0-2:", int((mx <= 0).sum()))
for u in cands:
    print(f"unit {u}: max pre-activation {mx[u]:.2f}, |row| {np.linalg.norm(w['7.weight'][u]):.2f}, W9 col range "
          f"[{w['9.weight'][:, u].min():.3f}, {w['9.weight'][:, u].max():.3f}]")
