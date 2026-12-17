"""Print pixel values of a region for several consecutive pictures.
python pixdump.py EP POS0 POS1 Y0 Y1 X0 X1"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import NAMES, load_trace  # noqa: E402

ep, p0, p1, y0, y1, x0, x1 = map(int, sys.argv[1:8])
t, _ = load_trace(0)
r = np.flatnonzero(t["episode"] == ep)
for pos in range(p0, p1):
    i = r[pos]
    p = t["picture"][i].astype(int)
    print(f"--- ep {ep} pos {pos} x {t['x_before'][i]} act {NAMES[t['action'][i]]}")
    print("    " + " ".join(f"{x:3d}" for x in range(x0, x1)))
    for y in range(y0, y1):
        print(f"{y:2d}  " + " ".join(("  ." if p[y, x] == 137 else f"{p[y, x]:3d}") for x in range(x0, x1)))
