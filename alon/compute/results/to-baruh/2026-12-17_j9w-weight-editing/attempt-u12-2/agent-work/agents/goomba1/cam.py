"""goomba1: exact camera offset (screen left edge in level px) for frames with x in [60, 430].

1. ground rows 75-83 identify cam mod 16 (16 clusters, ground texture period 16 px).
2. coarse cam from the ?-block (level x 256..271) bottom edge in row 56 (value ~122), with sub-column interpolation.
3. residue of each cluster = circular mean of coarse cam mod 16; exact cam = residue + 16*round((coarse - residue)/16).
Saves cam.npz: idx (trace rows), cam (int, -1 if unknown), coarse (float).
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
pic, x, ep, step = t["picture"].astype(np.float32), t["x_before"], t["episode"], t["step"]
cid = np.load(OUT / "cid.npy")
PX = 256 / 84.0
sel = np.flatnonzero((x >= 40) & (x <= 430))
coarse = np.full(len(pic), np.nan)
for i in sel:
    r = pic[i, 56]
    # runs of block-bottom value
    m = np.abs(r - 122) <= 3
    cols = np.flatnonzero(m)
    if len(cols) < 3:
        continue
    # first run of length >= 3
    runs = np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1)
    runs = [u for u in runs if len(u) >= 3]
    if not runs:
        continue
    c0 = runs[0][0]
    # sub-column: fraction of block in column c0-1
    if c0 >= 1:
        v = r[c0 - 1]
        frac = np.clip((137 - v) / (137 - 122), 0, 1)
    else:
        frac = 0.0
    edge = c0 - frac  # left edge in column units
    coarse[i] = 256 - edge * PX
ok = ~np.isnan(coarse)
res = {}
for c in np.unique(cid[sel]):
    m = sel[(cid[sel] == c) & ok[sel]]
    if len(m) == 0:
        continue
    ang = 2 * np.pi * (coarse[m] % 16) / 16
    mean = np.angle(np.exp(1j * ang).mean()) % (2 * np.pi) * 16 / (2 * np.pi)
    spread = np.abs(np.exp(1j * ang).mean())
    res[c] = (mean, spread, len(m))
print("cluster residues (cid: residue, coherence, n):")
for c, (mu, sp, n) in sorted(res.items(), key=lambda kv: kv[1][0]):
    print(f"  {c:3d}: {mu:6.2f} {sp:.3f} {n}")
cam = np.full(len(pic), -1, np.int64)
for i in sel:
    if np.isnan(coarse[i]) or cid[i] not in res:
        continue
    r0 = int(round(res[cid[i]][0])) % 16
    cam[i] = r0 + 16 * int(round((coarse[i] - r0) / 16))
err = coarse[sel] - cam[sel]
good = cam[sel] >= 0
print("frames:", len(sel), "with cam:", int(good.sum()), " |coarse-exact| mean %.2f max %.2f" % (np.abs(err[good]).mean(), np.abs(err[good]).max()))
np.savez(OUT / "cam.npz", idx=sel, cam=cam[sel], coarse=coarse[sel])
# sanity: screen position of Mario
sp = x[sel] - cam[sel]
print("Mario screen x (x - cam) percentiles 5/25/50/75/95:", np.percentile(sp[good], [5, 25, 50, 75, 95]))
