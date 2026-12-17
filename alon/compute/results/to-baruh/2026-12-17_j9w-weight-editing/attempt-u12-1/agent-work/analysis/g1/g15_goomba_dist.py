"""Goomba distance (left edge of the nearest ground object ahead minus Mario's x, screen px; from the round-1 object table
work/analysis/enemies/enemies_000.npz, call 0, which is identical to call 1 for x < 330) at every decision with x in
[XLO, XHI] of the given episodes, with posture, recorded action and try1 greedy/aPref.
Usage: python work/analysis/g1/g15_goomba_dist.py XLO XHI EP [EP ...]"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "enemies"))
from g1lib import load_call_data, SH, apref  # noqa: E402
from enemylib import load_objs, ground_enemies  # noqa: E402

xlo, xhi = int(sys.argv[1]), int(sys.argv[2])
eps = [int(a) for a in sys.argv[3:]]
d = load_call_data(0)
o, by_row = load_objs()
ap = apref(d["Q1"])
for e in eps:
    print(f"--- ep {e}")
    for k in np.flatnonzero((d["episode"] == e) & (d["x_before"] >= xlo) & (d["x_before"] <= xhi)):
        i = d["rows"][k]
        ge = ground_enemies(o, by_row, i, d["x_before"][k], lo=-40, hi=200)
        st = 'G' if d['on_ground'][k] else ('^' if d['ascending'][k] else ('v' if d['descending'][k] else '-'))
        gs = " ".join(f"{r:+.0f}" for r, _ in ge) if ge else "-"
        print(f"  s{d['step'][k]:3d} x{d['x_before'][k]:4d} {st}{d['mario_row_bottom'][k]:3d} rec {SH[d['action'][k]]:3s}{'*' if d['random'][k] else ' '}"
              f" try1 {SH[d['g1'][k]]:3s} aP {ap[k]:+6.2f} | goomba rel x: {gs}")
