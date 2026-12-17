"""Pit geometry in level x, measured from the recorded pictures (both calls).

For every recorded picture with a known camera, picture column j shows level x = camera + (j + 0.5) * 256/84 - 0.5.
The ground is 2 blocks tall (screen y 208..239 = picture rows ~73..83). A level column belongs to a pit when the
ground rows there show sky (grey ~137, nearly constant) instead of the ground brick pattern.
Prints the per-level-x profile around the two pits and writes pit_geometry.json.
Usage: python geometry.py"""
import json
import numpy as np
from pitlib import load, HERE

S = 256 / 84
XJ = (np.arange(84) + 0.5) * S - 0.5
L = 1700
acc = np.zeros(L)
acc2 = np.zeros(L)
cnt = np.zeros(L)
for call in (0, 1):
    res, tr, z = load(call)
    cam = z["camera_x"]
    pic = tr["picture"]
    rows = np.flatnonzero((cam >= 800) & (cam <= 1450) & (z["cam_ok"] > 0))
    for i in rows:
        band = pic[i, 75:83].astype(np.float64)       # ground rows (below any standing Mario's feet)
        mean = band.mean(0)
        sd = band.std(0)
        X = np.round(cam[i] + XJ).astype(int)
        ok = (X >= 0) & (X < L)
        np.add.at(acc, X[ok], mean[ok])
        np.add.at(acc2, X[ok], sd[ok])
        np.add.at(cnt, X[ok], 1)
with np.errstate(invalid="ignore"):
    m = acc / cnt
    s = acc2 / cnt
print("level x: mean grey of rows 75-82 / within-column sd (sky ~137 with sd ~0; ground: pattern, sd > 10)")
for lo, hi in ((1080, 1160), (1350, 1450)):
    for x in range(lo, hi, 2):
        if cnt[x] > 0:
            print(f"x {x:5d} n {int(cnt[x]):4d} mean {m[x]:6.1f} sd {s[x]:5.1f} {'PIT' if s[x] < 3 and abs(m[x]-137) < 8 else ''}")
        else:
            print(f"x {x:5d} n    0")


def edges(lo, hi):
    xs = np.arange(lo, hi)
    pit = np.array([cnt[x] > 0 and s[x] < 3 and abs(m[x] - 137) < 8 for x in xs])
    idx = xs[pit]
    return int(idx.min()), int(idx.max())


p1 = edges(1080, 1160)
p2 = edges(1340, 1460)
print("pit 1 sky columns (picture-column centres, +-1.5 px):", p1)
print("pit 2 sky columns:", p2)
# block grid: pits start and end at multiples of 16
g1 = (int(round(p1[0] / 16.0) * 16), int(round((p1[1] + 1) / 16.0) * 16))
g2 = (int(round(p2[0] / 16.0) * 16), int(round((p2[1] + 1) / 16.0) * 16))
print("snapped to the 16-px block grid: pit1 [%d, %d)  pit2 [%d, %d)" % (g1 + g2))
(HERE / "pit_geometry.json").write_text(json.dumps({"pit1": g1, "pit2": g2, "pit1_sky": p1, "pit2_sky": p2}, indent=1))
