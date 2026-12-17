"""Print decisions with state and enemy columns. Usage:
   python work/analysis/units/u_rows.py last N EP [EP ...]      (last N decisions of each episode)
   python work/analysis/units/u_rows.py ep EP FROM TO            (steps FROM..TO-1)
   Optional env-free extra: append 'units U1,U2,...' to also print those hidden activations."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, NAMES  # noqa: E402

args = sys.argv[1:]
units = []
if "units" in args:
    k = args.index("units")
    units = [int(u) for u in args[k + 1].split(",")]
    args = args[:k]
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
E = dict(np.load(HERE / "enemies_000.npz"))
ep, st = tr["episode"], tr["step"]
sel = []
if args[0] == "last":
    nlast = int(args[1])
    for e in map(int, args[2:]):
        m = np.flatnonzero(ep == e)
        sel.append((e, m[-nlast:]))
else:
    e, lo, hi = int(args[1]), int(args[2]), int(args[3])
    sel.append((e, np.flatnonzero((ep == e) & (st >= lo) & (st < hi))))
for e, rows in sel:
    print(res["episodes"][e])
    for i in rows:
        q = tr["q"][i]
        o = np.argsort(-q)
        vs = "gnd" if z["on_ground"][i] else ("asc" if z["ascending"][i] else ("dsc" if z["descending"][i] else ("air" if z["airborne"][i] else "nf")))
        extra = " ".join(f"u{u}={tr['hidden'][i, u]:.1f}" for u in units)
        print(f" r{i:5d} s{st[i]:4d} x{tr['x_before'][i]:4d} {NAMES[tr['action'][i]]:6s}{'*' if tr['random'][i] else ' '} "
              f"g={NAMES[o[0]]:6s} 2nd={NAMES[o[1]]:6s} gap {q[o[0]] - q[o[1]]:5.2f} qmax {q[o[0]]:6.2f} apref {z['a_pref'][i]:+6.2f} "
              f"{vs} feet {z['mario_row_bottom'][i]:3d} dy {z['dy'][i]:+4.0f} Aprev {z['a_held_prev'][i]:+d} run {z['a_run'][i]:2d} "
              f"enemy {E['e_ahead_dcol'][i]:5.1f} {extra}")
