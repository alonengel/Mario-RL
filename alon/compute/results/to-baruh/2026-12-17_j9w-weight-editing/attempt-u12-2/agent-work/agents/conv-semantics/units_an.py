"""Active hidden units: W9 columns, activity by situation, contributions to key Q differences,
and channel/position decomposition of their 7.weight rows."""
import numpy as np
from common import load, ME, NAMES

np.set_printoptions(precision=2, suppress=True, linewidth=220)
d = load()
H = d["hidden"].astype(np.float32)
W7, b7, W9, b9 = d["W7"], d["b7"], d["W9"], d["b9"]
feat = d["feat"]
q = d["q"]
alive = np.flatnonzero((H > 0).any(0))
sx, pd = d["sx"], d["pipe_dist"]
stuck = q.max(1) < 5
normal = q.max(1) > 40
pinned = sx <= 6
print("n alive", len(alive))
# contributions to some Q differences, averaged over all states
pairs = [(4, 5), (4, 9), (3, 9), (4, 11), (1, 9), (2, 5)]
print("unit | frac act: all stuck normal pinned | mean h | W9 col (12) | mean contrib to Q[a]-Q[b] over all states for pairs", pairs)
rows = []
for h in alive:
    fr = [(H[m, h] > 0).mean() for m in (np.ones(len(H), bool), stuck, normal, pinned)]
    contrib = [(H[:, h] * (W9[a, h] - W9[b, h])).mean() for a, b in pairs]
    rows.append((h, fr, H[:, h].mean(), W9[:, h], contrib))
    print(f"{h:3d} | {fr[0]:.2f} {fr[1]:.2f} {fr[2]:.2f} {fr[3]:.2f} | {H[:, h].mean():5.2f} | " +
          " ".join(f"{v:+.3f}" for v in W9[:, h]) + " | " + " ".join(f"{v:+.2f}" for v in contrib))
# total Q contributions: which units dominate the overall Q level?
print("\nunits ranked by mean |h*W9[4]| (contribution to Q[R+A+B] level):")
lev = np.array([np.abs(H[:, h] * W9[4, h]).mean() for h in alive])
for k in np.argsort(-lev)[:15]:
    h = alive[k]
    print(f"  {h:3d} mean|h*W9[4]| {lev[k]:.2f}  W9[4]={W9[4, h]:+.3f}")
# W9 differences std per unit (how much does the unit discriminate actions)
print("\nunits ranked by std of W9 column (action discrimination) * mean activation:")
disc = np.array([W9[:, h].std() * H[:, h].mean() for h in alive])
for k in np.argsort(-disc)[:20]:
    h = alive[k]
    print(f"  {h:3d} std(W9)={W9[:, h].std():.3f} mean h={H[:, h].mean():5.2f}  best act {NAMES[np.argmax(W9[:, h])]} worst {NAMES[np.argmin(W9[:, h])]}")
np.save(ME / "alive_units.npy", alive)
