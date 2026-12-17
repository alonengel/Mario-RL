"""Per-decision dump of one episode with state-table columns and detected objects (relative to Mario).
Usage: python work/analysis/enemies/ep_dump.py EP FROM TO"""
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
q = tr["q"]
print(res["episodes"][e])
m = np.flatnonzero((tr["episode"] == e) & (tr["step"] >= lo) & (tr["step"] < hi))
for i in m:
    od = np.argsort(-q[i])
    top = " ".join(f"{NAMES[a]}={q[i][a]:6.2f}" for a in od[:3])
    k = np.flatnonzero(o["row"] == i)
    objs = " ".join(f"[{o['lx'][j]-tr['x_before'][i]:+.0f} r{o['top'][j]}-{o['bottom'][j]} n{o['npx'][j]}]" for j in k
                    if o["bottom"][j] >= 40)
    st = 'G' if z['on_ground'][i] else ('^' if z['ascending'][i] else ('v' if z['descending'][i] else '-'))
    print(f" st {tr['step'][i]:4d} x {tr['x_before'][i]:4d} {NAMES[tr['action'][i]]:6s}{'*' if tr['random'][i] else ' '}"
          f"| {top} | aP {z['a_pref'][i]:6.2f} | sx {z['mario_screen_x'][i]:3d} ft {z['mario_row_bottom'][i]:3d} {st}"
          f"{'CJ' if z['can_jump'][i] else '  '}{'JS' if z['jump_start'][i] else '  '} ar {z['a_run'][i]:2d} | {objs}")
