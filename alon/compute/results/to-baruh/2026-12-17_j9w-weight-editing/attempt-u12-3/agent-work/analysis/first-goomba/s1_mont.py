"""Render labeled montages of an episode range: python s1_mont.py EP FROMPOS TOPOS OUTNAME [cols] [scale]"""
import sys
from fg import *  # noqa
from mont import labeled_tile, save

e, a0, a1, name = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
cols = int(sys.argv[5]) if len(sys.argv) > 5 else 6
scale = int(sys.argv[6]) if len(sys.argv) > 6 else 3
t, res, w = load_all()
r = ep_rows(t, e)
a1 = min(a1, len(r) - 1)
tiles = []
for p in range(a0, a1 + 1):
    i = r[p]
    lab = f"{p} x{t['x_before'][i]} {SHORT[t['action'][i]]}{'*' if t['random'][i] else ''} Q{t['q'][i].max():.0f}"
    tiles.append(labeled_tile(t["picture"][i], lab, scale=scale))
out = HERE / name
save(out, tiles, cols)
print("saved", out, len(tiles), "tiles")
