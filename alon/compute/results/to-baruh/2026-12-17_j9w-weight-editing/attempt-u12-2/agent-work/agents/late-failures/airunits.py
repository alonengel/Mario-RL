"""Which hidden units separate 'Mario in the air' from 'Mario on the ground' in normal mode (Q>40)?
Air/ground from action-prior's tracker top row (ground standing ~66; air < 58). Also rising vs falling."""
import numpy as np

from common import load, ROOT

d = load()
ep, step, x, q, act, rnd, H, w = d["ep"], d["step"], d["x"], d["q"], d["act"], d["rnd"], d["H"], d["w"]
W9 = w["9.weight"]
top = np.load(ROOT / "work/agents/action-prior/mario_track.npz")["top"].astype(float)
mq = q.max(1)
prev_top = np.r_[np.nan, top[:-1]]
first = np.r_[True, ep[1:] != ep[:-1]]
prev_top[first] = np.nan
vy = top - prev_top  # >0: moving down (falling), <0: rising
normal = (mq > 40) & (top >= 0)
ground = normal & (top >= 64) & (np.abs(np.nan_to_num(vy, nan=99)) <= 1)
air = normal & (top < 58) & (top >= 20)
rising = air & (vy <= -2)
falling = air & (vy >= 2)
print(f"normal states with track: {normal.sum()}, ground {ground.sum()}, air {air.sum()} (rising {rising.sum()}, falling {falling.sum()})")


def auc(a, b):
    # P(a > b) for samples a (positive class) vs b
    s = np.concatenate([a, b])
    r = s.argsort().argsort().astype(float) + 1
    ra = r[:len(a)].sum()
    return (ra - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


alive = np.flatnonzero((H[normal] > 0).mean(0) > 0.05)
res = []
for h in alive:
    res.append((h, auc(H[air, h], H[ground, h]), H[air, h].mean(), H[ground, h].mean(), auc(H[falling, h], H[rising, h]),
                H[falling, h].mean(), H[rising, h].mean()))
res = np.array(res)
print("\nunits best separating AIR (high) from GROUND: unit AUC meanAir meanGround | AUC(falling>rising) meanFall meanRise | W9 Rab-Rb")
for r in res[np.argsort(-res[:, 1])][:12]:
    h = int(r[0])
    print(f"  {h:3d} {r[1]:.3f} {r[2]:7.2f} {r[3]:7.2f} | {r[4]:.3f} {r[5]:7.2f} {r[6]:7.2f} | {W9[4,h]-W9[3,h]: .3f}")
print("units best separating GROUND (high) from AIR:")
for r in res[np.argsort(res[:, 1])][:12]:
    h = int(r[0])
    print(f"  {h:3d} {r[1]:.3f} {r[2]:7.2f} {r[3]:7.2f} | {r[4]:.3f} {r[5]:7.2f} {r[6]:7.2f} | {W9[4,h]-W9[3,h]: .3f}")
print("units best separating FALLING (high) from RISING:")
for r in res[np.argsort(-res[:, 4])][:10]:
    h = int(r[0])
    print(f"  {h:3d} {r[1]:.3f} {r[2]:7.2f} {r[3]:7.2f} | {r[4]:.3f} {r[5]:7.2f} {r[6]:7.2f} | {W9[4,h]-W9[3,h]: .3f}")
print("units best separating RISING (high) from FALLING:")
for r in res[np.argsort(res[:, 4])][:10]:
    h = int(r[0])
    print(f"  {h:3d} {r[1]:.3f} {r[2]:7.2f} {r[3]:7.2f} | {r[4]:.3f} {r[5]:7.2f} {r[6]:7.2f} | {W9[4,h]-W9[3,h]: .3f}")
# what does the policy do in each class?
from common import SHORT
for nm, m in (("ground", ground), ("rising", rising), ("falling", falling)):
    g = m & ~rnd
    hh = np.bincount(act[g], minlength=12)
    dd = q[m, 4] - q[m, 3]
    print(f"{nm:8s} greedy: " + ", ".join(f"{SHORT[i]}:{hh[i]}" for i in np.argsort(-hh)[:6] if hh[i]) +
          f" | Q[Rab]-Q[Rb]: p10 {np.percentile(dd,10):.2f} p50 {np.median(dd):.2f} p90 {np.percentile(dd,90):.2f}")
