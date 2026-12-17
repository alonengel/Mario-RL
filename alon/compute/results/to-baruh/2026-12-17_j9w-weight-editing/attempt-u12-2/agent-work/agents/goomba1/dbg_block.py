"""goomba1: print where non-sky pixels are in rows 49-56 (block row) and ground row 76 for consecutive frames."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
pic, x, ep, step = t["picture"].astype(np.int16), t["x_before"], t["episode"], t["step"]
e = int(sys.argv[1]); s0 = int(sys.argv[2]); s1 = int(sys.argv[3])
for s in range(s0, s1 + 1):
    i = np.flatnonzero((ep == e) & (step == s))[0]
    p = pic[i]
    blk = np.flatnonzero((np.abs(p[52:55] - 137) > 6).any(0))
    print(f"step {s} x {x[i]}: block-row nonsky cols {blk.tolist()}  ground76[:12] {p[76, :12].tolist()}")
