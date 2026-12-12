"""Locate Mario in each picture of a trace (normalised template matching) and cache: work/pos_CALL.npz.

Saved per decision:
  row   top row of Mario's sprite, normalised so that 66 = standing on the normal ground
  col   left col of the sprite
  air   True = jump pose (in the air after a jump), False = walk pose (on something)
  score normalised correlation of the winning template (1 = perfect); below ~0.8 = unreliable
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F

SKY = 137.0
T_JUMP = np.array([[137, 137, 135, 134, 140, 143],
                   [137, 135, 117, 117, 131, 149],
                   [137, 137, 143, 157, 146, 136],
                   [137, 132, 140, 144, 135, 136],
                   [148, 130, 113, 107, 113, 131],
                   [139, 123, 95, 100, 112, 130],
                   [136, 131, 123, 131, 136, 137]], dtype=np.float32) - SKY
# walk pose, rows 67..71 when standing on the normal ground (row 72 is mixed with the ground, left out)
T_WALK = [np.array(a, dtype=np.float32) - SKY for a in (
    [[137, 136, 130, 131, 136, 137], [137, 131, 119, 123, 132, 137], [137, 138, 156, 156, 150, 138],
     [137, 139, 138, 143, 147, 137], [137, 125, 105, 115, 140, 137]],
    [[137, 136, 124, 120, 130, 136], [137, 136, 129, 140, 140, 139], [137, 136, 148, 158, 147, 140],
     [137, 134, 124, 119, 134, 137], [137, 132, 127, 122, 115, 137]],
    [[137, 129, 119, 126, 135, 137], [137, 131, 138, 140, 140, 137], [136, 142, 159, 148, 143, 137],
     [136, 128, 118, 129, 138, 137], [135, 124, 130, 109, 135, 137]],
    [[137, 137, 132, 130, 135, 137], [137, 135, 119, 123, 128, 136], [137, 137, 148, 161, 152, 141],
     [137, 139, 138, 138, 152, 138], [137, 133, 108, 108, 137, 137]],
    [[137, 137, 134, 129, 133, 137], [137, 137, 125, 120, 126, 134], [137, 136, 142, 160, 152, 147],
     [137, 139, 137, 138, 149, 142], [137, 137, 115, 106, 126, 140]],
)]


def ncc(pics, T):
    p = torch.from_numpy(pics.astype(np.float32) - SKY)[:, None]
    t = torch.from_numpy(T / np.linalg.norm(T))[None, None]
    num = F.conv2d(p, t)
    nrm = torch.sqrt(F.conv2d(p * p, torch.ones_like(t)))
    s = num / nrm.clamp_min(1e-6)
    s[nrm < 20] = -1
    return s[:, 0].numpy()


def best(s, r0, r1, cmax):
    s = s[:, r0:r1, :cmax]
    n = len(s)
    flat = s.reshape(n, -1)
    a = flat.argmax(1)
    rows, cols = np.divmod(a, s.shape[2])
    return rows + r0, cols, flat.max(1)


def locate(pics, ep, cmax=62):
    """Two passes: (1) free search; (2) search again only near the column that the confident
    detections of the same episode (within +-25 decisions) agree on."""
    nj = ncc(pics, T_JUMP)
    nw = np.stack([ncc(pics, T) for T in T_WALK]).max(0)
    rj, cj, sj = best(nj, 6, 72, cmax)
    rw, cw, sw = best(nw, 6, 73, cmax)
    air = sj >= sw
    row = np.where(air, rj, rw - 1)  # walk template starts one row below the sprite top
    col = np.where(air, cj, cw)
    score = np.maximum(sj, sw)
    n = len(pics)
    conf = score > 0.86
    for i in range(n):
        lo, hi = max(0, i - 25), min(n, i + 26)
        m = conf[lo:hi] & (ep[lo:hi] == ep[i])
        if m.sum() < 3 or conf[i]:
            continue
        c0 = int(np.median(col[lo:hi][m]))
        a, b = max(c0 - 2, 0), c0 + 3
        sjw = nj[i, 6:72, a:b]
        sww = nw[i, 6:73, a:b]
        if sjw.max() >= sww.max():
            r, c = np.unravel_index(sjw.argmax(), sjw.shape)
            row[i], col[i], air[i], score[i] = r + 6, c + a, True, sjw.max()
        else:
            r, c = np.unravel_index(sww.argmax(), sww.shape)
            row[i], col[i], air[i], score[i] = r + 6 - 1, c + a, False, sww.max()
    return row, col, air, score


if __name__ == "__main__":
    call = sys.argv[1]
    t = np.load(f"log/calls/{call}/trace.npz")
    row, col, air, score = locate(t["picture"], t["episode"])
    np.savez(f"work/pos_{call}.npz", row=row, col=col, air=air, score=score)
    print("score quantiles 1/5/25/50/75%", np.quantile(score, [0.01, 0.05, 0.25, 0.5, 0.75]).round(3))
    print("frac air", air.mean().round(3), "frac score<0.8", (score < 0.8).mean().round(3))
    print("row hist", np.bincount(row)[:80])
    print("col hist", np.bincount(col))
