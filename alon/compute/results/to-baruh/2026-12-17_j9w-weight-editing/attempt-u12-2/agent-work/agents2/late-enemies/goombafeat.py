"""Which conv features carry 'goomba close ahead' in each region? For region R: mean feature over states with the
nearest goomba 5-40 px ahead minus mean over states in the same region with no goomba within 120 px.
Prints the top features (channel, row, col) per region, and unit 122's input weights on them."""
import numpy as np

from common import CUR, ROOT, load_net, trace

OUT = ROOT / "work" / "agents2" / "late-enemies"
d = np.load(OUT / "gapunits.npz")
G, F, X, C = d["G"], d["F"], d["X"], d["C"]
feats = []
for call in (0, 1, 2):
    t = trace(call)
    L = np.load(OUT / f"loc_{call}.npz")
    ok = t["exact"] & (L["mc"][:, 0] > 8)
    feats.append(t["feat"][ok])
FE = np.concatenate(feats)
w = load_net(CUR)
W122 = w["7.weight"][122]
regions = [("goomba1", (X >= 200) & (X < 400)), ("p3p4", (X >= 735) & (X < 905)), ("p2p3", (X >= 640) & (X < 735)),
           ("pair1500", (X >= 1400) & (X < 1600))]
for name, m in regions:
    close = m & (G >= 5) & (G <= 40)
    far = m & (np.isnan(G) | (G > 120))
    if close.sum() < 3 or far.sum() < 3:
        print(name, "too few", close.sum(), far.sum())
        continue
    diff = FE[close].mean(0) - FE[far].mean(0)
    o = np.argsort(-diff)[:12]
    print(f"\n{name}: close n={close.sum()} far n={far.sum()}")
    print("  feature (ch,row,col): diff, mean_close, mean_far, W7[122]")
    for f in o:
        c, r, col = f // 49, (f % 49) // 7, f % 7
        print(f"  {f:4d} (ch{c:2d},r{r},c{col}): {diff[f]:5.2f} {FE[close, f].mean():5.2f} {FE[far, f].mean():5.2f} {W122[f]:6.3f}")
    print(f"  unit-122 pre-activation contribution difference (close - far): {(diff * W122).sum():.2f}")
