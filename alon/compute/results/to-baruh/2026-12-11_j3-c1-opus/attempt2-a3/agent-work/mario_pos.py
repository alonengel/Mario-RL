"""Estimate Mario's sprite box in each traced picture (a statistic of the recorded game, no network involved).

The camera scrolls with Mario, so Mario stays near the same picture columns while the background moves left.
Background for frame t = median of neighbouring frames (t-3, t-2, t+2, t+3) shifted by the measured scroll.
Mario = pixels near his usual columns that differ from that background.
Writes work/pos_CALL.npz with arrays: top, bottom, left, right (picture rows/cols, -1 if not found), shift.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
call = int(sys.argv[1])
t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz"))
pics = t["picture"].astype(np.float32)
ep = t["episode"]
N = len(ep)


def shift_cols(img, s):
    """content moves LEFT by s columns (fractional, linear interp); out-of-range filled with nan."""
    c = np.arange(84) + s
    c0 = np.floor(c).astype(int)
    f = c - c0
    out = np.full_like(img, np.nan)
    ok = (c0 >= 0) & (c0 + 1 < 84)
    out[:, ok] = img[:, c0[ok]] * (1 - f[ok]) + img[:, c0[ok] + 1] * f[ok]
    return out


# 1) scroll between consecutive frames, by registration on everything outside Mario's band
shift = np.zeros(N, np.float32)
cand = np.arange(0, 4.01, 0.125)
mask_cols = np.ones(84, bool)
mask_cols[30:52] = False
for i in range(1, N):
    if ep[i] != ep[i - 1]:
        continue
    a, b = pics[i], pics[i - 1]
    best, bs = 1e9, 0.0
    for s in cand:
        sb = shift_cols(b, s)
        d = np.abs(a - sb)[12:, :][:, mask_cols]
        m = np.nanmean(d)
        if m < best:
            best, bs = m, s
    shift[i] = bs

# 2) background by median of shifted neighbours, then Mario box
top = np.full(N, -1)
bottom = np.full(N, -1)
left = np.full(N, -1)
right = np.full(N, -1)
cum = np.zeros(N)
for i in range(N):
    cum[i] = (cum[i - 1] + shift[i]) if i > 0 and ep[i] == ep[i - 1] else 0.0
for i in range(N):
    neigh = []
    for k in (-3, -2, 2, 3):
        j = i + k
        if 0 <= j < N and ep[j] == ep[i]:
            neigh.append(shift_cols(pics[j], cum[i] - cum[j]) if k < 0 else shift_cols(pics[j], -(cum[j] - cum[i])))
    if len(neigh) < 2:
        continue
    # for k<0: frame j is older; its content is to the RIGHT of where it is now -> move left by (cum[i]-cum[j])
    # for k>0: frame j is newer; its content is LEFT of where it is now -> move right by (cum[j]-cum[i])
    bg = np.nanmedian(np.stack(neigh), axis=0)
    diff = np.abs(pics[i] - bg)
    diff[np.isnan(diff)] = 0
    band = diff[12:74, 33:50] > 18
    rows = np.flatnonzero(band.sum(axis=1) >= 2)
    cols = np.flatnonzero(band.sum(axis=0) >= 1)
    if rows.size == 0:
        continue
    # keep the largest run of consecutive rows (Mario is one compact blob)
    runs, start = [], rows[0]
    for a_, b_ in zip(rows[:-1], rows[1:]):
        if b_ - a_ > 2:
            runs.append((start, a_))
            start = b_
    runs.append((start, rows[-1]))
    r0, r1 = max(runs, key=lambda r: r[1] - r[0])
    sub = band[r0:r1 + 1]
    cc = np.flatnonzero(sub.sum(axis=0) >= 1)
    top[i], bottom[i] = r0 + 12, r1 + 12
    left[i], right[i] = cc[0] + 33, cc[-1] + 33
np.savez(ROOT / "work" / f"pos_{call:03d}.npz", top=top, bottom=bottom, left=left, right=right, shift=shift)
print("done", N, "found", (top >= 0).mean())
