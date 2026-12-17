"""List detected objects (enemy_table.py output) for an episode's steps FROM..TO-1.
Usage: python work/analysis/enemies/objs.py EP FROM TO"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, NAMES  # noqa: E402

e, lo, hi = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
o = dict(np.load(HERE / "enemies_000.npz"))
m = np.flatnonzero((tr["episode"] == e) & (tr["step"] >= lo) & (tr["step"] < hi))
for i in m:
    k = np.flatnonzero(o["row"] == i)
    s = " ".join(f"[x{o['lx'][j]:.0f}-{o['rx'][j]:.0f} r{o['top'][j]}-{o['bottom'][j]} n{o['npx'][j]} v{o['vmin'][j]:.0f}/{o['vmax'][j]:.0f}]" for j in k)
    print(f"st {tr['step'][i]:4d} x {tr['x_before'][i]:4d} cam {z['camera_x'][i]:4d} feet {z['mario_row_bottom'][i]:3d} {NAMES[tr['action'][i]]:6s}{'*' if tr['random'][i] else ' '} q {tr['q'][i].max():6.1f} | {s}")
