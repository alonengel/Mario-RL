"""Dump decisions of each episode in an x window (default 180..380) with state-table columns.
Usage: python work/analysis/enemies/g1_dump.py [XLO] [XHI] [EP ...]
Offline only (reads log/calls/000 and the state table)."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, NAMES  # noqa: E402

xlo = int(sys.argv[1]) if len(sys.argv) > 1 else 180
xhi = int(sys.argv[2]) if len(sys.argv) > 2 else 380
eps = [int(a) for a in sys.argv[3:]] if len(sys.argv) > 3 else list(range(30))
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
q = tr["q"]
for e in eps:
    m = np.flatnonzero(tr["episode"] == e)
    r = res["episodes"][e]
    print(f"=== ep {e} start_steps {r['start_steps']} len {r['length']} max_x {r['max_x']} end {r['end']}")
    first = True
    for i in m:
        if not (xlo <= tr["x_before"][i] <= xhi):
            continue
        # stop after Mario passed xhi for good
        o = np.argsort(-q[i])
        top = " ".join(f"{NAMES[a]}={q[i][a]:6.2f}" for a in o[:3])
        print(f" st {tr['step'][i]:4d} x {tr['x_before'][i]:4d} dx {z['dx'][i]:5.1f} {NAMES[tr['action'][i]]:6s}{'*' if tr['random'][i] else ' '}"
              f" | {top} | aPref {z['a_pref'][i]:6.2f} | cam {z['camera_x'][i]:4d} sx {z['mario_screen_x'][i]:4d}"
              f" feet {z['mario_row_bottom'][i]:3d} dy {z['dy'][i]:5.1f} {'G' if z['on_ground'][i] else ('^' if z['ascending'][i] else ('v' if z['descending'][i] else '-'))}"
              f"{' CJ' if z['can_jump'][i] else '   '}{' JS' if z['jump_start'][i] else '   '} arun {z['a_run'][i]:2d}")
