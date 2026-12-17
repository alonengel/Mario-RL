"""Where are the stuck units active? x ranges, episodes, Q ranges."""
import numpy as np
from common import load, NAMES

d = load()
H, q, x, ep, step, act, rnd = d["H"], d["q"], d["x"], d["ep"], d["step"], d["act"], d["rnd"]
w = d["w"]
W9, b9 = w["9.weight"], w["9.bias"]
mq = q.max(1)
stuck = mq < 5
inter = (mq >= 5) & (mq <= 40)
normal = mq > 40
N = len(mq)
print("N", N, "stuck", stuck.sum(), "inter", inter.sum(), "normal", normal.sum())
# recompute Q from hidden to check
q2 = H @ W9.T + b9
print("max |q - q(hidden)|", np.abs(q2 - q).max())

active = (H > 0)
alive = np.flatnonzero(active.any(0))
print("alive units:", len(alive))
print(alive.tolist())
# per unit: activity in stuck/inter/normal
print("\nunit  fr_stuck fr_inter fr_norm  mean_stuck mean_inter mean_norm  max  ")
rows = []
for h in alive:
    rows.append((h, active[stuck, h].mean(), active[inter, h].mean(), active[normal, h].mean(),
                 H[stuck, h].mean(), H[inter, h].mean(), H[normal, h].mean(), H[:, h].max()))
rows.sort(key=lambda r: -(r[4] - r[6]))
for r in rows:
    print("%4d  %.3f %.3f %.3f   %7.2f %7.2f %7.2f  %6.2f" % r)

# episodes with stuck states
print("\nstuck states per episode:")
for e in np.unique(ep):
    m = ep == e
    if (stuck & m).sum():
        xs = x[stuck & m]
        print(f" ep {e:2d}: n_stuck {(stuck & m).sum():4d}  of {m.sum():4d} x range {xs.min()}-{xs.max()}  first stuck step {step[stuck & m].min()}")

# x histogram of stuck states
print("\nx histogram of stuck states (bin 16):")
h, b = np.histogram(x[stuck], bins=np.arange(0, 3300, 16))
for c, b0 in zip(h, b):
    if c:
        print(f"  {b0:4d}: {c}")
print("\nx histogram of inter states (bin 32):")
h, b = np.histogram(x[inter], bins=np.arange(0, 3300, 32))
for c, b0 in zip(h, b):
    if c:
        print(f"  {b0:4d}: {c}")
