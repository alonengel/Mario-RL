import sys, numpy as np
sys.path.insert(0, "work")
from util import *
P = np.load(sys.argv[1] if len(sys.argv) > 1 else "work/P0.npy")
x0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0
x1 = int(sys.argv[3]) if len(sys.argv) > 3 else P.shape[1]
# things that stand above the ground: per world column, the highest row that is not sky in rows 26..71 (pipes, stairs, blocks)
sky = 137
def runs(mask):
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None: start = i
        if not v and start is not None: out.append((start, i)); start = None
    if start is not None: out.append((start, len(mask)))
    return out
valid = ~np.isnan(P[40])
print("panorama valid up to", np.flatnonzero(valid).max())
# solid = dark or bright texture typical for pipes/blocks: use |P - sky| > 12 in a row band
for name, r0, r1 in (("ground rows 74-80 missing (pits)", 74, 80), ("rows 66-71 (objects standing on the ground: pipes, stairs, bushes, hills)", 66, 71),
                     ("rows 51-55 (low blocks / tall pipes / stairs)", 51, 55), ("rows 29-33 (high blocks / stairs)", 29, 33)):
    band = np.nan_to_num(P[r0:r1 + 1], nan=sky)
    if "pits" in name:
        m = (np.abs(band - sky) < 6).all(0) & valid
    else:
        m = (np.abs(band - sky) > 12).mean(0) > 0.6
    rr = [(a, b) for a, b in runs(m) if b - a >= 6 and a >= x0 and b <= x1]
    print(name, rr)
