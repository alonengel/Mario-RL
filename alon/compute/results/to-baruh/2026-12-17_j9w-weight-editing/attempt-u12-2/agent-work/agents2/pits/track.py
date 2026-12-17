"""Mario tracker for the pit region (x 900-1500), based on camera-compensated background subtraction.

For each frame f: the camera shift (in picture columns) to the previous frame of the same episode is found by a
1-D search (sub-column, linear interpolation) on picture rows 14-83. The static background of frame f is the
per-pixel median of frames f-3, f-2, f+2, f+3 shifted into f's camera. Mario = the blob of |frame - background| > THR
(rows 20-83) nearest to the expected column. Output per trace row: top row, bottom row, left/right col of the blob,
npix, camera (cumulative, in columns, per episode, arbitrary origin) -> track_CALL.npz in this folder.
"""
import sys
from pathlib import Path

import numpy as np

from common import trace

HERE = Path(__file__).resolve().parent
THR = 12


def shift_img(img, s):
    """out[:, j] = img[:, j + s] (linear interpolation), NaN outside."""
    w = img.shape[1]
    j = np.arange(w) + s
    j0 = np.floor(j).astype(int)
    fr = j - j0
    ok = (j0 >= 0) & (j0 + 1 <= w - 1)
    out = np.full(img.shape, np.nan)
    jj = j0[ok]
    out[:, ok] = img[:, jj] * (1 - fr[ok]) + img[:, jj + 1] * fr[ok]
    # exact integer positions at the right border
    edge = (j0 == w - 1) & (fr < 1e-6)
    out[:, edge] = img[:, w - 1][:, None]
    return out


def best_shift(a, b):
    """shift s (cols) such that a[:, j] ~ b[:, j + s]; a = current, b = previous frame."""
    A = a[14:84].astype(float)
    B = b[14:84].astype(float)
    best, bs = 1e18, 0.0
    for s in np.arange(-0.5, 5.01, 0.05):
        sb = shift_img(B, s)
        ok = np.isfinite(sb)
        err = np.mean((A[ok] - sb[ok]) ** 2)
        if err < best:
            best, bs = err, s
    return bs, best


def blobs(mask):
    """4-connected components with 1-pixel dilation tolerance: returns list of index arrays (rows, cols)."""
    H, W = mask.shape
    lab = np.zeros((H, W), int)
    n = 0
    out = []
    for r in range(H):
        for c in range(W):
            if mask[r, c] and lab[r, c] == 0:
                n += 1
                stack = [(r, c)]
                lab[r, c] = n
                pts = []
                while stack:
                    rr, cc = stack.pop()
                    pts.append((rr, cc))
                    for dr in (-2, -1, 0, 1, 2):
                        for dc in (-2, -1, 0, 1, 2):
                            r2, c2 = rr + dr, cc + dc
                            if 0 <= r2 < H and 0 <= c2 < W and mask[r2, c2] and lab[r2, c2] == 0:
                                lab[r2, c2] = n
                                stack.append((r2, c2))
                out.append(np.array(pts))
    return out


def run(call, xmin=900, xmax=1560):
    t = trace(call)
    ep, x, pic = t["episode"], t["x_before"], t["picture"]
    N = len(x)
    res = np.full((N, 7), np.nan)  # top, bottom, left, right, npix, cam_cols, err
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e)
        if x[m].max() < xmin:
            continue
        # frames of interest plus 3 neighbours
        sel = np.flatnonzero((x[m] >= xmin) & (x[m] <= xmax))
        lo, hi = max(sel.min() - 3, 0), min(sel.max() + 3, len(m) - 1)
        idx = m[lo:hi + 1]
        cam = np.zeros(len(idx))
        for k in range(1, len(idx)):
            s, err = best_shift(pic[idx[k]], pic[idx[k - 1]])
            cam[k] = cam[k - 1] + s
        prev_c = None
        for k in range(len(idx)):
            i = idx[k]
            if not (xmin <= x[i] <= xmax):
                continue
            cands = []
            for d in (-3, -2, 2, 3):
                kk = k + d
                if 0 <= kk < len(idx):
                    cands.append(shift_img(pic[idx[kk]].astype(float), cam[k] - cam[kk]))
            if len(cands) < 2:
                continue
            B = np.nanmedian(np.stack(cands), 0)
            D = np.abs(pic[i].astype(float) - B)
            D[~np.isfinite(D)] = 0
            mask = D > THR
            mask[:20] = False
            # ground texture rows: only count pixels where the background is sky (pits)
            gm = np.abs(B[73:] - 137) > 3
            mask[73:][gm] = False
            bl = [b for b in blobs(mask) if 4 <= len(b) <= 70 and (b[:, 0].max() - b[:, 0].min()) <= 9
                  and (b[:, 1].max() - b[:, 1].min()) <= 8 and b[:, 0].min() >= 32
                  and 22 <= b[:, 1].mean() <= 56]
            if not bl:
                continue
            # expected Mario column: previous detection in this episode, else ~44 (running, camera locked)
            pc = prev_c if (prev_c is not None and 30 <= prev_c <= 50) else 41.0
            def score(b):
                cc = b[:, 1].mean()
                return min(len(b), 25) - 1.5 * abs(cc - pc)
            b = max(bl, key=score)
            prev_c = b[:, 1].mean()
            res[i] = [b[:, 0].min(), b[:, 0].max(), b[:, 1].min(), b[:, 1].max(), len(b), cam[k], 0]
    np.savez(HERE / f"track_{call}.npz", top=res[:, 0], bottom=res[:, 1], left=res[:, 2], right=res[:, 3],
             npix=res[:, 4], camcol=res[:, 5])
    print("call", call, "tracked", np.isfinite(res[:, 0]).sum())


if __name__ == "__main__":
    for c in [int(a) for a in sys.argv[1:]] or [0, 1, 2]:
        run(c)
