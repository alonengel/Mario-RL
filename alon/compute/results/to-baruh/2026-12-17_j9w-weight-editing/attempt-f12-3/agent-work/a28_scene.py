"""Which hidden units are specific to a stretch of the level?  a28_scene.py X0 X1 [CALLS...]
For every unit: mean activation inside [X0, X1] and the largest mean over all other 40-pixel bins."""
import sys
import numpy as np
from lib import load_call, load_w, ACT

np.set_printoptions(precision=2, suppress=True, linewidth=250)
x0, x1 = int(sys.argv[1]), int(sys.argv[2])
calls = [int(v) for v in sys.argv[3:]] or [3, 4, 5]
hs, xs, es = [], [], []
for c in calls:
    tr, res = load_call(c)
    hs.append(tr["hidden"].astype(np.float32)); xs.append(tr["x_before"].astype(int)); es.append(tr["episode"] + 100 * c)
h, x = np.concatenate(hs), np.concatenate(xs)
inside = (x >= x0) & (x <= x1)
print(f"states inside [{x0},{x1}]: {inside.sum()} (episodes: {len(set(np.concatenate(es)[inside].tolist()))})")
bins = np.arange(0, 2000, 40)
means = []
for lo in bins:
    m = (x >= lo) & (x < lo + 40) & ~((x >= x0 - 30) & (x <= x1 + 30))
    means.append(h[m].mean(0) if m.sum() >= 10 else np.zeros(512))
means = np.array(means)
mi = h[inside].mean(0)
q10 = np.quantile(h[inside], 0.1, axis=0)
other = means.max(0)
where = bins[means.argmax(0)]
score = mi / (other + 1.0)
o = np.argsort(-score)[:14]
w = load_w()
W9c = w["9.weight"] - w["9.weight"].mean(0, keepdims=True)
print("unit: mean inside, q10 inside, max other-bin mean (bin), fraction active inside | centred output weights")
for u in o:
    print(f"  {u:3d}: {mi[u]:6.1f} {q10[u]:6.1f} {other[u]:6.1f} (x {where[u]}) {(h[inside][:, u] > 0).mean():.2f} | {W9c[:, u]}")
