"""goomba1: locate Mario and goomba in trace pictures by background subtraction.

Idea: two frames whose camera offsets differ by exactly 64 px show the same scenery shifted by exactly 21 columns
(84 cols = 256 px). Frames with equal camera offset mod 64 have identical ground rows (75-83). For a frame f, take frames g
with identical ground rows and x about 64 (or 128) px larger/smaller, verify that the scenery matches after the 21-col
(42-col) shift, and use the per-pixel median of the shifted matches as background. Sprite pixels = |f - bg| > THR.

Output (npz, one row per trace row in the x window): for every row, Mario box (top,bottom,left,right) and goomba box,
-1 if not found. Mario = sprite component whose columns overlap the predicted Mario column band; goomba = component with
very dark pixels at ground level to the right of Mario.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
pic, x, ep, step = t["picture"].astype(np.int16), t["x_before"], t["episode"], t["step"]
cid = np.load(OUT / "cid.npy")
N = len(pic)
R0, R1 = 28, 73  # rows analysed (above ground top row 72 inclusive)
THR = 10
sel = np.flatnonzero((x >= 100) & (x <= 420))


def match_score(a, b):
    """fraction of equal pixels among pixels that are not sky in a or b"""
    ns = (a != 137) | (b != 137)
    if ns.sum() < 20:
        return 0.0
    return float((a[ns] == b[ns]).mean())


# candidates per cluster
by_c = {}
for i in np.flatnonzero(x <= 560):
    by_c.setdefault(cid[i], []).append(i)
by_c = {k: np.array(v) for k, v in by_c.items()}

bg_all = np.full((N, 84, 84), -1, np.int16)
nmatch = np.zeros(N, np.int64)
for i in sel:
    f = pic[i]
    cands = by_c[cid[i]]
    layers = []
    for shift_px, sc in ((64, 21), (128, 42), (-64, -21), (-128, -42)):
        lo, hi = x[i] + shift_px - 40, x[i] + shift_px + 40
        cc = cands[(x[cands] >= lo) & (x[cands] <= hi) & (ep[cands] != -1)]
        for g in cc[:40]:
            G = pic[g]
            layer = np.full((84, 84), -1, np.int16)
            if sc > 0:
                a, b = f[R0:R1, 0:84 - sc], G[R0:R1, sc:84]
                if match_score(a, b) < 0.85:
                    continue
                layer[:, 0:84 - sc] = G[:, sc:84]
            else:
                s = -sc
                a, b = f[R0:R1, s:84], G[R0:R1, 0:84 - s]
                if match_score(a, b) < 0.85:
                    continue
                layer[:, s:84] = G[:, 0:84 - s]
            layers.append(layer)
    nmatch[i] = len(layers)
    if layers:
        L = np.stack(layers).astype(np.float32)
        L[L < 0] = np.nan
        with np.errstate(all="ignore"):
            med = np.nanmedian(L, axis=0)
        med = np.where(np.isnan(med), -1, np.round(med)).astype(np.int16)
        bg_all[i] = med

np.savez_compressed(OUT / "bg.npz", sel=sel, bg=bg_all[sel], nmatch=nmatch[sel])
print("frames:", len(sel), "with >=1 match:", int((nmatch[sel] > 0).sum()), "median matches:", float(np.median(nmatch[sel])))
