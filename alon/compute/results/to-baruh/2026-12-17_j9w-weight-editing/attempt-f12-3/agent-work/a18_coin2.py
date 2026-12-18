"""Coin-blink signal inside single static scenes: is one conv feature a usable clock everywhere?
For several stretches without scrolling: value of candidate features by coin phase of the newest frame."""
import numpy as np
from lib import load_call, load_w, episodes, feats

np.set_printoptions(precision=2, suppress=True, linewidth=250)
w = load_w()
stretches = [(1, 2, 100, 480, "c1 ep2 pipe3"), (1, 4, 110, 340, "c1 ep4 pipe3"), (1, 1, 150, 560, "c1 ep1 pipe4"),
             (0, 4, 300, 600, "c0 ep4 left edge"), (0, 24, 400, 600, "c0 ep24 x812"), (0, 3, 1000, 500, "c0 ep3 left edge")]
cands = [(4, 0, 1), (53, 0, 0), (25, 0, 1), (24, 0, 1), (24, 0, 2), (38, 0, 1), (4, 0, 0), (63, 0, 2), (2, 0, 0)]
allF = []
for call, ep, start, count, name in stretches:
    tr, res = load_call(call)
    sl = dict(episodes(tr))[ep]
    pic = tr["picture"][sl][start:start + count]
    x = tr["x_before"][sl][start:start + count]
    st = np.stack([pic[i - 3:i + 1] for i in range(3, len(pic))])
    F = feats(w, st).reshape(-1, 64, 7, 7)
    coin = st[:, :, 9, 29].astype(int)
    lvl = np.digitize(coin, [95, 140])  # 0 dark 1 mid 2 bright, per frame of the stack
    allb = (lvl == 2).all(1)
    newd = lvl[:, 3] == 0
    print(f"\n{name}: n={len(st)}, x range {x.min()}..{x.max()}, all-bright {allb.sum()}, newest-dark {newd.sum()}")
    for c, r, k in cands:
        v = F[:, c, r, k]
        print(f"  ({c:2d},{r},{k}) all-bright {v[allb].mean():6.2f} [{v[allb].min():5.2f},{v[allb].max():5.2f}]  newest-dark {v[newd].mean():6.2f} [{v[newd].min():5.2f},{v[newd].max():5.2f}]  other {v[~allb & ~newd].mean():6.2f} [{v[~allb & ~newd].min():5.2f},{v[~allb & ~newd].max():5.2f}]")
    allF.append((name, F, allb, newd))
# best features across scenes: min over scenes of (min newest-dark - max all-bright)
gap = None
for name, F, allb, newd in allF:
    g = F[newd].min(0) - F[allb].max(0)
    g2 = F[allb].min(0) - F[newd].max(0)
    gap = np.stack([g, g2]) if gap is None else np.minimum(gap, np.stack([g, g2]))
for s, lab in ((0, "dark > bright"), (1, "bright > dark")):
    o = np.argsort(-gap[s].ravel())[:8]
    print(f"\nfeatures with the largest worst-case gap ({lab}) over the scenes:")
    for i in o:
        c, r, k = np.unravel_index(i, gap[s].shape)
        print(f"  ({c},{r},{k}) worst-case gap {gap[s][c, r, k]:.3f}")
