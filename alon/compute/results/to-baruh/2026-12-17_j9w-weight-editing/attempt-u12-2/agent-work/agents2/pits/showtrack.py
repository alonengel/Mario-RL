"""Print tracker output for an episode: python showtrack.py CALL EP FROM TO"""
import sys
from pathlib import Path

import numpy as np

from common import SHORT, trace

HERE = Path(__file__).resolve().parent
call, e, s0, s1 = (int(a) for a in sys.argv[1:5])
t = trace(call)
tr = np.load(HERE / f"track_{call}.npz")
m = np.flatnonzero((t["episode"] == e) & (t["step"] >= s0) & (t["step"] <= s1))
for i in m:
    print(f"step {t['step'][i]} x {t['x_before'][i]} {SHORT[t['action'][i]]:3s}{'*' if t['random'][i] else ' '} "
          f"rows {tr['top'][i]:.0f}-{tr['bottom'][i]:.0f} cols {tr['left'][i]:.0f}-{tr['right'][i]:.0f} n {tr['npix'][i]:.0f} cam {tr['camcol'][i]:.2f}")
