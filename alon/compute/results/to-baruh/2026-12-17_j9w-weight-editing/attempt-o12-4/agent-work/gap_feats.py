"""Which conv-3 features (64 channels x 7 x 7, feature = c*49 + row*7 + col) respond to the pit ahead?
Bottom feature row (row 6) covers picture rows 48..83 (the ground is at rows ~70..83)."""
import numpy as np

Fe = np.concatenate([np.load("work/feats_000.npy"), np.load("work/feats_001.npy")])
xb, mq, ep = [], [], []
for c in ["000", "001"]:
    t = np.load("log/calls/" + c + "/trace.npz")
    xb.append(t["x_before"]); mq.append(t["q"].max(1)); ep.append(t["episode"])
xb, mq = np.concatenate(xb), np.concatenate(mq)
F = Fe.reshape(-1, 64, 7, 7)
pit1 = (xb >= 1040) & (xb <= 1100)            # pit 1 (x~1104..1135) ahead of Mario on screen
pit2 = (xb >= 1310) & (xb <= 1372)            # pit 2 (x~1376..1423) ahead
nopit = (xb >= 300) & (xb <= 980) & (mq > 20)  # pipes and goombas, flat ground, normal play
print("frames: pit1 ahead %d, pit2 ahead %d, no pit %d" % (pit1.sum(), pit2.sum(), nopit.sum()))
res = []
for ch in range(64):
    for col in range(7):
        for row in (5, 6):
            a = F[pit1, ch, row, col]
            b = F[nopit, ch, row, col]
            if a.mean() < 0.5:
                continue
            sep = (np.percentile(a, 10) - np.percentile(b, 99))
            res.append((sep, ch, row, col, a.mean(), np.percentile(a, 10), b.mean(), np.percentile(b, 99), b.max(),
                        F[pit2, ch, row, col].mean() if pit2.sum() else np.nan))
res.sort(reverse=True)
print("best features: (pit1 p10 - nopit p99)")
for r in res[:12]:
    print("  ch %2d row %d col %d | pit1 mean %6.2f p10 %6.2f | nopit mean %6.2f p99 %6.2f max %6.2f | pit2 mean %6.2f | sep %6.2f" % (
        r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[0]))
