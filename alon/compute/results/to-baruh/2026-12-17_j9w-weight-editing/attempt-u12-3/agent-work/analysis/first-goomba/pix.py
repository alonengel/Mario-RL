"""Print pixel values of a trace picture region: python pix.py EP POS Y0 Y1 X0 X1"""
import sys
from fg import *  # noqa

e, pos, y0, y1, x0, x1 = map(int, sys.argv[1:7])
t, res, w = load_all()
r = ep_rows(t, e)
p = t["picture"][r[pos]].astype(int)
print(f"ep {e} pos {pos} x {t['x_before'][r[pos]]} act {NAMES[t['action'][r[pos]]]}")
print("    " + " ".join(f"{x:3d}" for x in range(x0, x1)))
for y in range(y0, y1):
    print(f"{y:2d}  " + " ".join(f"{p[y, x]:3d}" for x in range(x0, x1)))
