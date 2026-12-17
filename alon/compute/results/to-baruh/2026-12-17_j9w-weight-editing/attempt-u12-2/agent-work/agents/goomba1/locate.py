"""goomba1: exact camera offset + panorama background + Mario/goomba boxes for frames with x in [40, 430].

cam: ground rows 75-83 -> cam mod 16 (cluster, residue assigned by rank of the circular-mean coarse estimate);
coarse cam from the first block-bottom run in row 56 (?-block at level 256 if the run is short, brick row at 320 if long).
Background: for phase = cam mod 64, frames with equal phase show level columns J = j + 21*(cam-phase)/64 identically.
Per (phase, row, J) median over frames, excluding Mario's predicted columns. Sprite = |pic - bg| > THR.
Mario box: sprite pixels within Mario's predicted column band. Goomba: sprite pixels at rows 62-72 right of Mario's band
containing a very dark pixel (<70) (goomba's black), or the rightmost ground-level blob.
Saves loc.npz with per-row arrays over the full trace (-1 where unknown).
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
pic = t["picture"].astype(np.int16)
x, ep, step = t["x_before"], t["episode"], t["step"]
cid = np.load(OUT / "cid.npy")
N = len(pic)
PX = 256 / 84.0
sel = np.flatnonzero((x >= 40) & (x <= 430))

# ---- coarse cam
coarse = np.full(N, np.nan)
for i in sel:
    r = pic[i, 56].astype(np.float32)
    cols = np.flatnonzero(np.abs(r - 122) <= 3)
    if len(cols) < 3:
        continue
    runs = [u for u in np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1) if len(u) >= 3]
    if not runs:
        continue
    # merge runs separated by <=2 cols (bricks with ?-blocks inside)
    groups = [list(runs[0])]
    for u in runs[1:]:
        if u[0] - groups[-1][-1] <= 3:
            groups[-1].extend(u)
        else:
            groups.append(list(u))
    g0 = groups[0]
    c0 = g0[0]
    width = g0[-1] - g0[0] + 1
    ref = 256 if width <= 8 else 320
    if c0 == 0:
        continue  # partially off-screen: unreliable
    v = r[c0 - 1]
    frac = np.clip((137 - v) / (137 - 122), 0, 1)
    coarse[i] = ref - (c0 - frac) * PX

# ---- residues by rank
ok = ~np.isnan(coarse)
mus = {}
for c in np.unique(cid[sel]):
    m = sel[(cid[sel] == c) & ok[sel]]
    if len(m) < 5:
        continue
    ang = 2 * np.pi * (coarse[m] % 16) / 16
    mus[c] = (np.angle(np.exp(1j * ang).mean()) % (2 * np.pi)) * 16 / (2 * np.pi)
order = sorted(mus, key=lambda c: mus[c])
# rotate so that the smallest estimate gets residue round(min estimate)
base = int(round(mus[order[0]])) % 16
resid = {c: (base + k) % 16 for k, c in enumerate(order)}
print("cluster -> (estimate, residue):", {int(c): (round(mus[c], 2), resid[c]) for c in order})
cam = np.full(N, -1, np.int64)
for i in sel:
    if np.isnan(coarse[i]) or cid[i] not in resid:
        continue
    r0 = resid[cid[i]]
    cam[i] = r0 + 16 * int(round((coarse[i] - r0) / 16))
# fill episodes' early frames (x <= 112: no scroll yet, cam = 0) when block not visible
for i in sel:
    if cam[i] < 0 and x[i] <= 100:
        cam[i] = 0
good = sel[cam[sel] >= 0]
d = coarse[good] - cam[good]
dd = d[~np.isnan(d)]
print("frames", len(sel), "with cam", len(good), "|coarse-cam| mean %.2f p99 %.2f max %.2f" % (np.abs(dd).mean(), np.percentile(np.abs(dd), 99), np.abs(dd).max()))

# ---- panorama background
mcol = (x - cam) / PX  # Mario's left edge column
phase = cam % 64
J0 = (cam - phase) // 64 * 21
JMAX = int(J0[good].max()) + 84
pano_sum = {}
stacks = {}
for i in good:
    stacks.setdefault(int(phase[i]), []).append(i)
bg = np.full((N, 84, 84), -1, np.int16)
cover = np.zeros(N, np.int64)
for ph, lst in stacks.items():
    lst = np.array(lst)
    P = np.full((len(lst), 84, JMAX), np.nan, np.float32)
    for k, i in enumerate(lst):
        img = pic[i].astype(np.float32).copy()
        a = int(np.floor(mcol[i])) - 2
        b = int(np.ceil(mcol[i])) + 7
        img[:, max(a, 0):max(min(b, 84), 0)] = np.nan
        P[k, :, J0[i]:J0[i] + 84] = img
    with np.errstate(all="ignore"):
        med = np.nanmedian(P, axis=0)
        cnt = (~np.isnan(P)).sum(0)
    for i in lst:
        B = med[:, J0[i]:J0[i] + 84]
        C = cnt[:, J0[i]:J0[i] + 84]
        bg[i] = np.where(np.isnan(B) | (C < 2), -1, np.round(B)).astype(np.int16)
        cover[i] = int((C[28:73] >= 2).mean() * 100)
print("background coverage (rows 28-72, % pixels with >=2 frames): median", np.median(cover[good]))

# ---- sprites
THR = 12
m_top = np.full(N, -1); m_bot = np.full(N, -1); m_l = np.full(N, -1); m_r = np.full(N, -1)
g_l = np.full(N, -1); g_r = np.full(N, -1); g_top = np.full(N, -1)
for i in good:
    B = bg[i]
    P = pic[i]
    diff = (np.abs(P - B) > THR) & (B >= 0)
    diff[:28] = False
    diff[73:] = False
    # mask block rows at the ?-block (level 256-272) and brick row (level 320-400): flashing / bumped blocks
    for lx0, lx1 in ((254, 274), (318, 402)):
        c0 = int(np.floor((lx0 - cam[i]) / PX)); c1 = int(np.ceil((lx1 - cam[i]) / PX))
        if c1 > 0 and c0 < 84:
            diff[47:57, max(c0, 0):min(c1, 84)] = False
    a = max(int(np.floor(mcol[i])) - 1, 0)
    b = min(int(np.ceil(mcol[i])) + 6, 84)
    if b > a:
        band = diff[:, a:b]
        rows = np.flatnonzero(band.any(1))
        if len(rows):
            m_top[i], m_bot[i] = rows[0], rows[-1]
            cols = np.flatnonzero(band.any(0)) + a
            m_l[i], m_r[i] = cols[0], cols[-1]
    # goomba: ground-level sprite pixels right of Mario band with a dark pixel
    gz = diff[60:73].copy()
    gz[:, :b] = False
    dark = (P[60:73] < 75) & gz
    cols = np.flatnonzero(dark.any(0))
    if len(cols):
        c0 = cols[0]
        # extend to the blob around the first dark column
        blob = np.flatnonzero(gz[:, max(c0 - 4, 0):min(c0 + 6, 84)].any(0)) + max(c0 - 4, 0)
        g_l[i], g_r[i] = blob[0], blob[-1]
        rr = np.flatnonzero(gz[:, g_l[i]:g_r[i] + 1].any(1))
        g_top[i] = rr[0] + 60 if len(rr) else -1
np.savez(OUT / "loc.npz", cam=cam, coarse=coarse, mcol=mcol, m_top=m_top, m_bot=m_bot, m_l=m_l, m_r=m_r,
         g_l=g_l, g_r=g_r, g_top=g_top, cover=cover)
np.save(OUT / "bg_sel.npy", bg[sel])
np.save(OUT / "bg_idx.npy", sel)
print("Mario found in", int((m_top[good] >= 0).sum()), "of", len(good), "; goomba found in", int((g_l[good] >= 0).sum()))
