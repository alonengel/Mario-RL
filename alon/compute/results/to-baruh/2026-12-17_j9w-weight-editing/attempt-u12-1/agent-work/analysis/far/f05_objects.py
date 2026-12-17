"""Moving objects (enemies, shells, power-ups, score pop-ups) in the far level, per decision, from the residual of each
picture against the static far panorama (pano_far.npz). Mario's box (state table) is masked; the flashing ? blocks
(known grid positions, f04_layout.py) are masked. Connected blobs of |picture - background| > THR with >= 4 pixels.
Each blob: level x range [x0, x1] (screen px, from the picture columns), picture rows [r0, r1], pixel count n, and
'b'/'d' = brighter / darker than the background on average.
Usage: python work/analysis/far/f05_objects.py CALL EP [FROM TO] [THR]
Library use: from f05_objects import objects_in
"""
import sys
import numpy as np
from farlib import load, HERE, S, short, tag

R0 = 12
_D = None
QBLOCKS = [(1504, 1520, 28, 34), (1696, 1712, 50, 57), (1744, 1760, 50, 57), (1744, 1760, 27, 34), (1792, 1808, 50, 57),
           (1600, 1632, 50, 57), (1504, 1520, 50, 57)]   # (x0, x1, row0, row1): ?-blocks and bumpable bricks
XJ = (np.arange(84) + 0.5) * S - 0.5


def pano():
    global _D
    if _D is None:
        _D = dict(np.load(HERE / "pano_far.npz"))
    return _D


def background(cam):
    g = pano()["g"]
    X = cam + XJ
    lo = np.clip(np.floor(X).astype(int), 0, g.shape[1] - 2)
    f = X - np.floor(X)
    return g[:, lo] * (1 - f)[None, :] + g[:, lo + 1] * f[None, :]


def components(mask):
    lab = np.zeros(mask.shape, np.int32)
    n = 0
    H, W = mask.shape
    for r in range(H):
        for c in range(W):
            if mask[r, c] and not lab[r, c]:
                n += 1
                stack = [(r, c)]
                lab[r, c] = n
                while stack:
                    a, b = stack.pop()
                    for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                        aa, bb = a + da, b + db
                        if 0 <= aa < H and 0 <= bb < W and mask[aa, bb] and not lab[aa, bb]:
                            lab[aa, bb] = n
                            stack.append((aa, bb))
    return lab, n


def objects_in(pic, cam, z=None, i=None, thr=30, mario_mask=True):
    bg = background(cam)
    p = pic[R0:].astype(np.float64)
    res = p - bg
    m = np.abs(res) > thr
    X = cam + XJ
    for x0, x1, r0, r1 in QBLOCKS:
        cols = (X >= x0 - 3) & (X <= x1 + 3)
        m[max(0, r0 - R0 - 1):r1 - R0 + 1, cols] = False
    if mario_mask and z is not None:
        col = z["mario_col"][i] if np.isfinite(z["mario_col"][i]) else z["mario_col_pred"][i]
        top, bot = z["mario_row_top"][i], z["mario_row_bottom"][i]
        c0, c1 = int(np.floor(col - 3)), int(np.ceil(col + 3))
        if z["found"][i] and top >= 0:
            m[max(0, top - R0 - 1):bot - R0 + 2, max(0, c0):min(84, c1 + 1)] = False
        else:
            m[:, max(0, c0):min(84, c1 + 1)] = False
    lab, n = components(m)
    out = []
    for k in range(1, n + 1):
        rr, cc = np.nonzero(lab == k)
        if len(rr) < 4:
            continue
        sgn = "b" if res[rr, cc].mean() > 0 else "d"
        out.append((float(X[cc.min()] - S / 2), float(X[cc.max()] + S / 2), int(rr.min() + R0), int(rr.max() + R0),
                    len(rr), sgn))
    return sorted(out)


if __name__ == "__main__":
    call, e = int(sys.argv[1]), int(sys.argv[2])
    lo = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    hi = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 6
    thr = float(sys.argv[5]) if len(sys.argv) > 5 else 30
    res, tr, z = load(call)
    m = np.flatnonzero((tr["episode"] == e) & (tr["step"] >= lo) & (tr["step"] < hi))
    for i in m:
        cam = int(z["camera_x"][i])
        obs = objects_in(tr["picture"][i], cam, z, i, thr)
        s = "  ".join(f"[{a:.0f}-{b:.0f} r{r0}-{r1} n{n}{sg}]" for a, b, r0, r1, n, sg in obs)
        print(f"s{tr['step'][i]:4d} x{tr['x_before'][i]:5d} {short(tr['action'][i]):>4s}{'*' if tr['random'][i] else ' '} "
              f"ft {z['mario_row_top'][i]:3d}-{z['mario_row_bottom'][i]:3d} {tag(z, i)} cam {cam}: {s}")
