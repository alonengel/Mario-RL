"""1-px column tuning of S3 (=f2538+f2530+f1214) and companions for a 4-tile and 3-tile pipe on the clean background,
static stacks; plus real static states grouped by the observed pipe-3/pipe-4 rim column."""
import numpy as np
from probe_lib import make_bg, SPR, feats, static
from deteval import data
from common import ME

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


cols = list(range(20, 60))
R4 = feats(np.stack([static(paste_crop(bg, "pipe4", 50, c)) for c in cols])).reshape(len(cols), -1)
R3 = feats(np.stack([static(paste_crop(bg, "pipe4", 56, c)) for c in cols])).reshape(len(cols), -1)
for name, R in (("4-tile", R4), ("3-tile", R3)):
    S3 = R[:, 2538] + R[:, 2530] + R[:, 1214]
    print(f"\n{name} pipe, rim left col c (picture): S3 and parts")
    print("   col  " + "".join(f"{c:5d}" for c in cols))
    print("   S3   " + "".join(f"{v:5.1f}" for v in S3))
    for f, nm in ((2538, "f2538"), (2530, "f2530"), (1214, "f1214"), (2391, "f2391"), (2539, "f2539"), (2537, "f2537")):
        print(f"   {nm}" + "".join(f"{v:5.1f}" for v in R[:, f]))
# real static states: rim column of the 4-tile pipe from camfix landmarks
d = data()
F = d["feat"].astype(np.float32)
cam, camv, x = d["cam"], d["camv"], d["x_before"]
S3r = F[:, 2538] + F[:, 2530] + F[:, 1214]
print("\nreal camera-static states with a 4-tile pipe in view: pipe-left screen col (from cam) vs S3")
for px in (736, 912):
    pc = (px - cam) * 84.0 / 256.0
    m = (camv == 0) & (pc > 20) & (pc < 60)
    for c0 in range(20, 60, 2):
        mm = m & (pc >= c0) & (pc < c0 + 2)
        if mm.sum() >= 3:
            print(f"   pipe x{px}: pipe col {c0}-{c0 + 2}: n={mm.sum():5d} S3 p10 {np.percentile(S3r[mm], 10):5.1f} p50 {np.median(S3r[mm]):5.1f} p90 {np.percentile(S3r[mm], 90):5.1f}")
