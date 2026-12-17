"""Task 2c: hypothesis tests for the low-regime units.

H1 static input: activation vs d3 (whole picture change over 3 decisions), g3 (ground rows change = scrolling), s3 (play area)
H2 tall pipe in front of Mario: activation vs dpipe (level px to the next pipe block point) and Mario's screen x
H3 Mario near the left screen edge: activation vs mx (Mario's screen x in px)
"""
import numpy as np

from lr_common import HERE, basic, regime

d = basic()
g = np.load(HERE / "geometry.npz")
h, qmax, x, ep, pos = d["h"], d["qmax"], d["x"], d["ep"], d["pos"]
reg = regime(qmax)
low = reg == "low"
d3, g3, s3, g1, mx, dpipe = g["d3"], g["g3"], g["s3"], g["g1"], g["mx"], g["dpipe"]
UNITS = [129, 432, 463, 335, 137, 322, 349, 244, 379, 367, 148, 446, 329]
ok = ~np.isnan(d3)


def rank(a):
    r = np.empty(len(a))
    r[np.argsort(a, kind="stable")] = np.arange(len(a))
    return r


def spearman(a, b):
    return np.corrcoef(rank(a), rank(b))[0, 1]


print("Spearman correlation of activation with static-ness measures (rows with >= 3 earlier rows)")
print("unit   d3(all)  g3(all)  s3(all) | d3(low)  s3(low) | d3(high) g3(high)")
hi = reg == "high"
for u in UNITS:
    a = h[:, u]
    print(f"u{u:3d}  {spearman(a[ok], d3[ok]):7.2f}  {spearman(a[ok], g3[ok]):7.2f}  {spearman(a[ok], s3[ok]):7.2f} | "
          f"{spearman(a[ok & low], d3[ok & low]):7.2f}  {spearman(a[ok & low], s3[ok & low]):7.2f} | "
          f"{spearman(a[ok & hi], d3[ok & hi]):7.2f}  {spearman(a[ok & hi], g3[ok & hi]):7.2f}")

# 2-way table: scrolling (g3 > 1) vs not, x Mario screen x bins, for rows in the pipe area with an SL estimate
area = ok & ~np.isnan(mx) & (x >= 440) & (x <= 1000)
scroll = g3 > 1.0
mxbins = [(-5, 8), (8, 40), (40, 80), (80, 105), (105, 130)]
print("\nMean activation by (scrolling?, Mario screen x) in the pipe area x 440..1000; n rows; frac low regime")
hdr = []
cells = []
for sc in (True, False):
    for lo_, hi_ in mxbins:
        m = area & (scroll == sc) & (mx > lo_) & (mx <= hi_)
        cells.append(m)
        hdr.append(f"{'S' if sc else 'N'}{lo_}-{hi_}")
print("unit  " + " ".join(f"{c:>9s}" for c in hdr))
print("n     " + " ".join(f"{m.sum():9d}" for m in cells))
print("low%  " + " ".join(f"{(low[m].mean() if m.sum() else np.nan):9.2f}" for m in cells))
for u in UNITS:
    print(f"u{u:3d}  " + " ".join(f"{(h[m, u].mean() if m.sum() else np.nan):9.2f}" for m in cells))

# H2: non-scrolling vs scrolling as a function of distance to the next pipe (dpipe) for Mario at the scroll position
print("\nMean activation vs distance to the next pipe block point (Mario at screen x >= 80, i.e. near scroll position)")
dbins = [(-3, 2), (2, 16), (16, 40), (40, 80), (80, 140)]
cells, hdr = [], []
for sc in (True, False):
    for lo_, hi_ in dbins:
        m = area & (mx >= 80) & (scroll == sc) & (dpipe > lo_) & (dpipe <= hi_)
        cells.append(m)
        hdr.append(f"{'S' if sc else 'N'}{lo_}..{hi_}")
print("unit  " + " ".join(f"{c:>9s}" for c in hdr))
print("n     " + " ".join(f"{m.sum():9d}" for m in cells))
print("low%  " + " ".join(f"{(low[m].mean() if m.sum() else np.nan):9.2f}" for m in cells))
for u in UNITS:
    print(f"u{u:3d}  " + " ".join(f"{(h[m, u].mean() if m.sum() else np.nan):9.2f}" for m in cells))

# Which pipe is in front: compare pipe 2 (x 594) vs pipe 3 (722) vs pipe 4 (898) at the base (dpipe <= 2)
print("\nAt a pipe base (dpipe in [-2,2], Mario screen x >= 80): mean activation per pipe")
for name, px in (("p2", 594), ("p3", 722), ("p4", 898)):
    m = area & (np.abs(x - px) <= 2) & (mx >= 80)
    print(f"  {name} n={m.sum():4d} low%={low[m].mean():.2f}  " + " ".join(f"u{u}={h[m, u].mean():5.1f}" for u in UNITS))

# Left-edge rows by screen (which pipe/scroll): SL bins
print("\nLeft-edge rows (mx <= 8) by screen-left SL bin: n, low%, activations")
for lo_, hi_ in ((440, 500), (500, 560), (560, 640), (640, 760), (760, 900)):
    m = ok & (mx <= 8) & (g["SL"] > lo_) & (g["SL"] <= hi_)
    if m.sum():
        print(f"  SL {lo_}-{hi_} n={m.sum():5d} low%={low[m].mean():.2f} " + " ".join(f"u{u}={h[m, u].mean():5.1f}" for u in UNITS))
