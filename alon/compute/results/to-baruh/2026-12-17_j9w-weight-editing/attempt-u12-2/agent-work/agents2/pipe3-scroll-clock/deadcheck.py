"""Max pre-activation over traces 000-002 (current net) for candidate carrier units."""
import numpy as np

from common import ME, load_call, load_w, CUR

w = load_w(CUR)
cands = [3, 33, 158, 255, 344, 369, 413, 475, 1, 2, 4, 5]
mx = {u: -1e9 for u in cands}
for c in (0, 1, 2):
    T = np.load(ME / f"table_{c:03d}.npz")
    for u in cands:
        mx[u] = max(mx[u], float(T["zc"][:, u].max()))
for u in cands:
    print(f"unit {u:3d}: max pre-activation {mx[u]:7.2f}, |W9 col| {np.abs(w['9.weight'][:, u]).max():.3f}, "
          f"row norm {np.linalg.norm(w['7.weight'][u]):.3f}")
