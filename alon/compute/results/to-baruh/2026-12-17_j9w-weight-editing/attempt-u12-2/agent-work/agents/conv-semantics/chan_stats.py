"""Per-channel statistics of the 3136 conv features on the recorded trace."""
import numpy as np
from common import load, frame_diff, ME

np.set_printoptions(precision=2, suppress=True, linewidth=200)
d = load()
F = d["feat"].astype(np.float32).reshape(-1, 64, 7, 7)
N = F.shape[0]
nz = (F > 0)
print("overall fraction of nonzero features: %.3f" % nz.mean())
chan_frac = nz.mean((0, 2, 3))
chan_mean = F.mean((0, 2, 3))
chan_max = F.max((0, 2, 3))
# spatial variability: std over states of each position, averaged
pos_std = F.std(0)  # (64,7,7)
dead_feat = (F.max(0) == 0)
print("features never active:", int(dead_feat.sum()), "of 3136")
print("channels: frac nonzero, mean, max, #positions never active, mean std over states")
for c in range(64):
    print(f"  ch{c:2d} frac {chan_frac[c]:.3f} mean {chan_mean[c]:6.3f} max {chan_max[c]:6.2f} dead_pos {int(dead_feat[c].sum()):2d} std {pos_std[c].mean():.3f}")
np.save(ME / "feat_mean_map.npy", F.mean(0))
np.save(ME / "feat_std_map.npy", pos_std)
# static label
mdiff, maxdiff, ndiff = frame_diff(d)
np.save(ME / "framediff.npy", np.stack([mdiff, maxdiff, ndiff], 1))
print("frame diff (mean abs, rows16+): percentiles", np.percentile(mdiff, [0, 10, 25, 50, 75, 90, 100]))
print("num pixels |diff|>20: percentiles", np.percentile(ndiff, [0, 10, 25, 50, 75, 90, 100]))
