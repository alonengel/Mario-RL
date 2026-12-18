"""Goombas in the picture: columns that contain a very dark pixel (< 70) in rows 63..71.
1) sanity: how often, at which columns, how wide are the runs;
2) which bottom-row conv features respond to a goomba at a given place (statistics only).
a29_goomba.py CALL [CALL ...]"""
import sys
import numpy as np
from lib import load_call, load_w, stacks, feats, ACT

np.set_printoptions(precision=2, suppress=True, linewidth=250)
w = load_w()
Fs, Gs, Xs = [], [], []
for call in [int(v) for v in sys.argv[1:]]:
    tr, res = load_call(call)
    idx, st = stacks(tr)
    newest = st[:, 3].astype(int)
    dark = (newest[:, 63:72, :] < 70).any(1)  # (N, 84) per column
    F = feats(w, st).reshape(-1, 64, 7, 7)[:, :, 5:7, :]  # rows 5 and 6 of the map
    Fs.append(F.astype(np.float32)); Gs.append(dark); Xs.append(tr["x_before"][idx].astype(int))
F, G, x = np.concatenate(Fs), np.concatenate(Gs), np.concatenate(Xs)
np.savez("work/goomba_data.npz", F=F, G=G, x=x)
print("frames:", len(G), " with dark columns:", int(G.any(1).sum()))
print("dark-column count per frame (histogram 0..15+):", np.bincount(np.minimum(G.sum(1), 15)))
print("how often each column is dark (per 1000 frames):")
print((1000 * G.mean(0)).round(0).astype(int))
# by x of Mario
for lo, hi in ((0, 200), (200, 330), (330, 600), (600, 740), (740, 900), (900, 1200), (1200, 1460), (1460, 1600), (1600, 2000)):
    m = (x >= lo) & (x < hi)
    if m.sum():
        print(f"x in [{lo},{hi}): frames {m.sum()}, with dark cols {G[m].any(1).mean():.2f}, mean n dark cols when present {G[m][G[m].any(1)].sum(1).mean() if G[m].any() else 0:.1f}")
