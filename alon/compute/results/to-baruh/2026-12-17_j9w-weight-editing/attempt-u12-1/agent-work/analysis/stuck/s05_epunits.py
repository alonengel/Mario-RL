"""Per-decision listing with stuck-unit activations.
Usage: python work/analysis/stuck/s05_epunits.py EP FROM TO
Columns: step x feet dy g(on_ground) aprev action qmax | h349 h322 h367 h379 h432 | Q of RAB, RA, RB, A, LAB, up relative to max"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call  # noqa: E402

SHORT = ["0", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "dn", "up"]
e, lo, hi = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
m = np.flatnonzero((tr["episode"] == e) & (tr["step"] >= lo) & (tr["step"] < hi))
print(res["episodes"][e])
H = tr["hidden"].astype(np.float32)
for i in m:
    q = tr["q"][i].astype(np.float64)
    rel = q - q.max()
    print(f"{tr['step'][i]:4d} x {tr['x_before'][i]:4d} sx {z['mario_screen_x'][i]:4d} feet {z['mario_row_bottom'][i]:3d} dy {z['dy'][i]:5.1f} "
          f"g{int(z['on_ground'][i])} ap{z['a_held_prev'][i]:2d} {SHORT[tr['action'][i]]:>3s}{'*' if tr['random'][i] else ' '} "
          f"qmax {q.max():6.2f} | {H[i,349]:5.1f} {H[i,322]:5.1f} {H[i,367]:5.1f} {H[i,379]:5.1f} {H[i,432]:5.1f} | "
          f"RAB {rel[4]:6.2f} RA {rel[2]:6.2f} RB {rel[3]:6.2f} A {rel[5]:6.2f} LAB {rel[9]:6.2f} up {rel[11]:6.2f}")
