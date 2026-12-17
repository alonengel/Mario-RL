"""Statistics only. Mario's screen position (state-table mario_screen_x) during right-running play: in the early stretch the
camera lags, so Mario sits at screen x 80-112 instead of ~115. Where else does that happen (both calls)?
Also: do early hop starts cluster at a screen x? Prints a table by x region of rows that are not stuck, on the ground
or airborne, with screen x in [60, 110].
Usage: python work/analysis/g1/g09_screenx.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g1lib import load_call_data, HA  # noqa: E402

for call in (0, 1):
    d = load_call_data(call)
    z = dict(np.load(HERE.parents[0] / "state" / f"state_{call:03d}.npz"))
    sx = z["mario_screen_x"][d["rows"]]
    x = d["x_before"]
    stuck = d["Q1"].max(1) < 5
    run = ~stuck & (z["dx"][d["rows"]] >= 6)
    print(f"=== call {call}: running rows (dx >= 6, not stuck) {run.sum()}")
    for lo in (0, 100, 150, 200, 250, 330, 450, 600, 700, 800, 900, 1000, 1200, 1400):
        hi = {0: 100, 100: 150, 150: 200, 200: 250, 250: 330, 330: 450, 450: 600, 600: 700, 700: 800, 800: 900,
              900: 1000, 1000: 1200, 1200: 1400, 1400: 4000}[lo]
        m = run & (x >= lo) & (x < hi)
        if m.sum() == 0:
            continue
        q = np.quantile(sx[m], [0.1, 0.5, 0.9])
        print(f"  x {lo:4d}-{hi:4d}: n {m.sum():4d}  screen x q10/50/90 {q[0]:5.0f} {q[1]:5.0f} {q[2]:5.0f}  frac sx<110: {(sx[m] < 110).mean():.2f}")
