"""Task 2b: the first decision of each episode where Qmax <= 5: what is on screen, which units switch on/off.

Writes img/first_drop_A.png / _B.png: per episode one montage row = pictures at first_low-4 .. first_low+1 (crop).
"""
import sys

import numpy as np

from lr_common import HERE, NAMES, basic

sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from png import montage, save_png, upscale  # noqa: E402

d = basic()
g = np.load(HERE / "geometry.npz")
h, q, qmax, x, ep, pos, act, rnd = d["h"], d["q"], d["qmax"], d["x"], d["ep"], d["pos"], d["act"], d["rnd"]
pics = d["t"]["picture"]
mx, dpipe, d3, g3 = g["mx"], g["dpipe"], g["d3"], g["g3"]
LOWU = [129, 432, 463, 335, 137, 322, 349, 244, 379, 367]
firsts = []
for e in range(30):
    rows = np.flatnonzero(ep == e)
    lo = rows[qmax[rows] <= 5]
    if len(lo):
        firsts.append(lo[0])

print("first low row per episode: x, Mario screen x (mx), dist to next pipe block (dpipe), ground-scroll g3, d3, recent actions")
on_counts = {}
off_counts = {}
for r in firsts:
    e = ep[r]
    k0 = max(r - 4, np.flatnonzero(ep == e)[0])
    hist = " ".join(f"{NAMES[act[i]]}{'*' if rnd[i] else ''}:{qmax[i]:.0f}" for i in range(k0, r + 1))
    print(f"ep {e:2d} pos {pos[r]:4d} x {x[r]:4d} mx {mx[r]:6.1f} dpipe {dpipe[r]:4d} g3 {g3[r]:5.2f} d3 {d3[r]:5.2f} "
          f"end {d['epend'][r]:10s} tte {d['tte'][r]:4d} | {hist}")
    # unit changes relative to 3 decisions earlier (or episode start)
    ref = max(r - 3, np.flatnonzero(ep == e)[0])
    dh = h[r] - h[ref]
    up = np.argsort(-dh)[:6]
    dn = np.argsort(dh)[:6]
    print("        on/up:   " + " ".join(f"u{u}:{h[ref, u]:.1f}->{h[r, u]:.1f}" for u in up if dh[u] > 0.5))
    print("        off/down:" + " ".join(f"u{u}:{h[ref, u]:.1f}->{h[r, u]:.1f}" for u in dn if dh[u] < -0.5))
    print("        low-units at ref -> first: " + " ".join(f"{u}:{h[ref, u]:.0f}->{h[r, u]:.0f}" for u in LOWU))
    for u in up:
        if dh[u] > 0.5:
            on_counts[u] = on_counts.get(u, 0) + 1
    for u in dn:
        if dh[u] < -0.5:
            off_counts[u] = off_counts.get(u, 0) + 1
print("\nunits among the top-6 risers at the first low row (count over episodes):", sorted(on_counts.items(), key=lambda kv: -kv[1])[:15])
print("units among the top-6 fallers:", sorted(off_counts.items(), key=lambda kv: -kv[1])[:15])

# average activation profile around the first-low row (relative offset -6..+3) for key units
print("\nmean activation of key units at offsets -6..+3 around the first low row (episodes with >= 6 rows before)")
offs = range(-6, 4)
use = [r for r in firsts if pos[r] >= 6 and d["tte"][r] > 3]
print("n episodes:", len(use))
print("off  Qmax  " + " ".join(f"u{u:<5d}" for u in LOWU + [471, 313, 267, 148, 446]))
for o in offs:
    rr = np.array(use) + o
    print(f"{o:+3d} {qmax[rr].mean():6.1f}  " + " ".join(f"{h[rr, u].mean():6.1f}" for u in LOWU + [471, 313, 267, 148, 446]))

# montages: per episode 6 frames (first-4 .. first+1), crop rows 36..80, cols around Mario
imgs = []
for r in firsts:
    e = ep[r]
    rows = np.flatnonzero(ep == e)
    c = int(np.clip((mx[r] if not np.isnan(mx[r]) else 100) * 84 / 256, 0, 84))
    c0 = int(np.clip(c - 18, 0, 84 - 44))
    for o in range(-4, 2):
        i = int(np.clip(r + o, rows[0], rows[-1]))
        im = pics[i, 36:80, c0:c0 + 44].copy()
        if o == 0:  # mark the first-low frame with a dark bar on top
            im[0:2, :] = 0
        imgs.append(upscale(im, 4))
half = (len(firsts) + 1) // 2
save_png(HERE / "img" / "first_drop_A.png", montage(imgs[:half * 6], cols=6, fill=255))
save_png(HERE / "img" / "first_drop_B.png", montage(imgs[half * 6:], cols=6, fill=255))
print("montage rows (A):", [int(ep[r]) for r in firsts[:half]], "(B):", [int(ep[r]) for r in firsts[half:]])
