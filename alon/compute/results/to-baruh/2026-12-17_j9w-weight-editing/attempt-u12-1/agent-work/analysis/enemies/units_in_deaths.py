"""Activations of chosen hidden units along death sequences and comparison states.
Usage: python work/analysis/enemies/units_in_deaths.py U1,U2,... EP FROM TO [EP FROM TO ...]"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, NAMES  # noqa: E402

res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
H = tr["hidden"].astype(np.float32)
units = [int(u) for u in sys.argv[1].split(",")]
args = list(map(int, sys.argv[2:]))
print("units:", units)
for t in range(0, len(args), 3):
    e, lo, hi = args[t:t + 3]
    m = np.flatnonzero((tr["episode"] == e) & (tr["step"] >= lo) & (tr["step"] < hi))
    print(f"=== ep {e}")
    for i in m:
        st = 'G' if z['on_ground'][i] else ('^' if z['ascending'][i] else ('v' if z['descending'][i] else '-'))
        print(f" st {tr['step'][i]:4d} x {tr['x_before'][i]:4d} {NAMES[tr['action'][i]]:6s}{'*' if tr['random'][i] else ' '} {st} ft {z['mario_row_bottom'][i]:3d} qmax {tr['q'][i].max():6.1f} aP {z['a_pref'][i]:6.2f} | "
              + " ".join(f"{H[i, u]:6.2f}" for u in units))
