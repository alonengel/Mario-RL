"""Features tuned to a 4-tile pipe further ahead (rim-left picture col 44..62) but not at 28..43:
synthetic 1-px tuning (static and synthetic-scroll s=3) + real-data values vs pipe distance."""
import numpy as np
from probe_lib import make_bg, SPR, feats, static
from deteval import data

np.set_printoptions(precision=1, suppress=True, linewidth=250)
bg = make_bg()


def paste_crop(img, name, r, c, max_row=71):
    p, m = SPR[name]
    out = img.copy()
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            rr, cc = r + i, c + j
            if 0 <= rr <= max_row and 0 <= cc < 84 and m[i, j]:
                out[rr, cc] = p[i, j]
    return out


def scrolled(c, s=3):
    # newest frame: pipe at c; older frames: pipe further right (camera further left)
    return np.stack([paste_crop(bg, "pipe4", 50, c + k * s) for k in (3, 2, 1, 0)])


cols = list(range(24, 66, 2))
R = feats(np.stack([static(paste_crop(bg, "pipe4", 50, c)) for c in cols])).reshape(len(cols), -1)
Rs = feats(np.stack([scrolled(c) for c in cols])).reshape(len(cols), -1)
cand = {"ch48r5c5": 2392, "ch48r5c6": 2393, "ch51r5c6": 2540, "ch4r5c5": 236, "ch4r5c6": 237, "ch38r5c5": 1902,
        "ch38r4c5": 1895, "ch38r4c6": 1896, "ch6r5c4": 333, "ch6r5c5": 334, "ch56r4c4": 2776, "ch56r4c5": 2777,
        "ch24r5c5": 1216, "ch2r5c5": 138, "ch48r5c4": 2391, "ch4r5c4": 235, "ch51r5c5": 2539}
print("col       " + "".join(f"{c:5d}" for c in cols))
for k, f in cand.items():
    print(f"{k:9s} " + "".join(f"{v:5.1f}" for v in R[:, f]) + "   (static)")
    print(f"{'':9s} " + "".join(f"{v:5.1f}" for v in Rs[:, f]) + "   (scroll s=3)")
d = data()
F = d["feat"].astype(np.float32)
pdist, ph, sx, camv = d["pipe_dist"], d["pipe_h"], d["sx"], d["camv"]
bins = [(-4, 8), (9, 20), (21, 35), (36, 50), (51, 65), (66, 90), (91, 130)]
print("\nreal data, 4-tile pipes, Mario sx>=60: median by pipe distance")
for k, f in cand.items():
    s = []
    for lo, hi in bins:
        m = (ph == 4) & (pdist >= lo) & (pdist <= hi) & (sx >= 60)
        s.append(f"{np.median(F[m, f]):5.2f}")
    m = (pdist > 130) & (sx >= 60)
    print(f"  {k:9s} " + " ".join(s) + f"   | no pipe within 130: p95 {np.percentile(F[m, f], 95):5.2f} p99 {np.percentile(F[m, f], 99):5.2f}")
print("  bins:", bins)
