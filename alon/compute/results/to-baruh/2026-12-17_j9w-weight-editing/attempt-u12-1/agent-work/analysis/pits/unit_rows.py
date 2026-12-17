"""Per-row activations of chosen units in an x window for all episodes (both calls) that reach it, with d to the
pit edge, feet row, action, a_pref; plus where else (outside the window) the first unit exceeds a threshold.
Usage: python unit_rows.py XLO XHI THR U [U ...]"""
import sys
import numpy as np
from pitlib import load, SHORT

xlo, xhi, thr = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
units = [int(a) for a in sys.argv[4:]]
last = 1100 if xhi <= 1200 else 1372
outside = []
for call in (0, 1):
    res, tr, z = load(call)
    H = tr["hidden"][:, units].astype(np.float32)
    xb = tr["x_before"]
    for e in np.unique(tr["episode"]):
        m = np.flatnonzero((tr["episode"] == e) & (xb >= xlo) & (xb <= xhi))
        if not len(m):
            continue
        print(f"--- c{call} ep{e}   units " + " ".join(f"{u:>5d}" for u in units))
        for i in m:
            print(f"  s{tr['step'][i]:4d} x {xb[i]:5d} d {last - xb[i]:4d} feet {z['mario_row_bottom'][i]:3d} "
                  f"{SHORT[tr['action'][i]]:4s}{'*' if tr['random'][i] else ' '} a_pref {z['a_pref'][i]:+6.2f} | "
                  + " ".join(f"{H[i, k]:5.1f}" for k in range(len(units))))
    o = np.flatnonzero(((xb < xlo - 30) | (xb > xhi + 60)) & (H[:, 0] > thr))
    for i in o:
        outside.append((call, tr["episode"][i], tr["step"][i], xb[i], z["mario_row_bottom"][i], z["qmax"][i], H[i, 0]))
print(f"\nrows outside [{xlo - 30}, {xhi + 60}] with unit {units[0]} > {thr}: {len(outside)}")
xs = np.array([o[3] for o in outside]) if outside else np.zeros(0)
if len(xs):
    hist, edges = np.histogram(xs, bins=[0, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 2000])
    print("x histogram:", {f"{int(edges[k])}-{int(edges[k+1])}": int(hist[k]) for k in range(len(hist)) if hist[k]})
    for o in outside[:40]:
        print(f"  c{o[0]} ep{o[1]} s{o[2]} x {o[3]} feet {o[4]} qmax {o[5]:.1f} h {o[6]:.1f}")
