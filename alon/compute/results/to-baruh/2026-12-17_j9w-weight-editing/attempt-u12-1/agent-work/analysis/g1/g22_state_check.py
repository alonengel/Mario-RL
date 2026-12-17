"""Print state-table posture columns for given rows (call 0), to check ground/air labels at the G1 landings.
Usage: python work/analysis/g1/g22_state_check.py EP STEP_FROM STEP_TO"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
e, a, b = (int(v) for v in sys.argv[1:4])
m = np.flatnonzero((z["episode"] == e) & (z["step"] >= a) & (z["step"] <= b))
cols = ["step", "x_before", "mario_row_bottom", "dy", "at_stand_row", "solid_below", "gap_below", "on_ground", "landing",
        "airborne", "ascending", "descending", "mario_reliable", "bg_behind"]
print(" ".join(f"{c[:10]:>10s}" for c in cols))
for i in m:
    print(" ".join(f"{float(z[c][i]):10.2f}" for c in cols))
