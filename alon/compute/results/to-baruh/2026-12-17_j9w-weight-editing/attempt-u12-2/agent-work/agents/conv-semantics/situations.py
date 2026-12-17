"""Situation labels on the recorded trace and the live features that separate them best."""
import numpy as np
from common import load, ME, frame_diff

np.set_printoptions(precision=2, suppress=True, linewidth=220)
d = load()
x, ep, q = d["x_before"], d["episode"], d["q"]
sx, pd, ph = d["sx"], d["pipe_dist"], d["pipe_h"]
cam = d["cam"]
idx = d["idx"]
F = d["feat"].astype(np.float32)
live = np.flatnonzero(F.max(0) > 0)
np.save(ME / "live_features.npy", live)
mdiff, maxdiff, ndiff = frame_diff(d)
camv = cam - cam[idx[:, 0]]           # camera scroll over the stack (3 decisions)
xv = x - x[idx[:, 0]]
exact = d["exact"]
labels = {
    "pinned": (sx <= 6) & exact,
    "pipe_right": (pd >= -4) & (pd <= 16) & exact,
    "static": (ndiff <= 5) & exact,
    "scrolling": (camv >= 12) & exact,
    "pit_ahead": (((x >= 1104 - 13 - 64) & (x <= 1104 - 13 + 8)) | ((x >= 1376 - 13 - 64) & (x <= 1376 - 13 + 8))) & exact,
}
np.savez(ME / "labels.npz", **labels, ndiff=ndiff, mdiff=mdiff, camv=camv, xv=xv)
for k, m in labels.items():
    print(f"{k}: {m.sum()} states, episodes {np.unique(ep[m]).tolist()[:30]}")
print("static vs camv: static states with camv>0:", int((labels['static'] & (camv > 0)).sum()),
      " static & |xv|>0:", int((labels['static'] & (xv != 0)).sum()))
print("ndiff histogram (bins 0,1-5,6-20,21-60,61-150,151-400,>400):",
      np.histogram(ndiff, [0, 1, 6, 21, 61, 151, 401, 10000])[0])


def rank(pos, neg, n=15):
    a, b = F[pos][:, live], F[neg][:, live]
    ma, mb = a.mean(0), b.mean(0)
    sa, sb = a.std(0), b.std(0)
    score = (ma - mb) / np.sqrt(0.5 * (sa ** 2 + sb ** 2) + 1e-3)
    o = np.argsort(-np.abs(score))[:n]
    for k in o:
        f = live[k]
        c, r, col = f // 49, (f % 49) // 7, f % 7
        # fraction of negatives above the positive 10th percentile (for positive-going) or below 90th (neg-going)
        if score[k] > 0:
            thr = np.percentile(a[:, k], 10)
            fp = (b[:, k] >= thr).mean()
        else:
            thr = np.percentile(a[:, k], 90)
            fp = (b[:, k] <= thr).mean()
        print(f"   f{f:4d} ch{c:2d} r{r} c{col}: in {ma[k]:5.2f}±{sa[k]:4.2f} out {mb[k]:5.2f}±{sb[k]:4.2f} d'={score[k]:+5.2f}  thr(p10/p90 in)={thr:5.2f} frac_out_passing={fp:.3f}")


ex = exact
print("\n== pinned vs not pinned (exact rows)")
rank(labels["pinned"], ex & (sx > 20))
print("\n== pipe_right vs pipe far (pd>60) & sx>=80")
rank(labels["pipe_right"], ex & ((pd > 60) | (pd < -4)) & (sx >= 80))
print("\n== static vs scrolling")
rank(labels["static"], labels["scrolling"])
print("\n== static vs moving-but-not-scrolling (ndiff>20, camv==0)")
rank(labels["static"], ex & (ndiff > 20) & (camv == 0))
print("\n== pit_ahead vs other running states with x>1000")
rank(labels["pit_ahead"], ex & (x > 1000) & ~labels["pit_ahead"])
