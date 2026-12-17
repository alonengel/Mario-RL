"""Per-decision dump (try1 network, recomputed exactly) for episodes of a call, x window.
Columns: step, x, recorded action (* random), try1 greedy, aPref (try1), feet row, posture (G ground, ^ up, v down,
- apex), CJ = can_jump, JS = jump start, ar = a_run, then selected unit activations (try1 hidden).
Usage: python work/analysis/g1/g02_dump.py CALL XLO XHI EP [EP ...] [--units 213,20,181]"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, NAMES  # noqa: E402

SH = ["0", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "D", "U"]
args = sys.argv[1:]
units = [213, 20, 181, 37, 447, 89, 122, 26]
if "--units" in args:
    k = args.index("--units")
    units = [int(u) for u in args[k + 1].split(",")]
    args = args[:k] + args[k + 2:]
call, xlo, xhi = int(args[0]), int(args[1]), int(args[2])
eps = [int(a) for a in args[3:]]
res, tr = load_call(call)
z = dict(np.load(HERE.parent / "state" / f"state_{call:03d}.npz"))
c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
pos = {int(r): k for k, r in enumerate(c["rows"])}
HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
for e in eps:
    print(f"--- call {call} ep {e} max_x {res['episodes'][e]['max_x']}  units: {units}")
    m = np.flatnonzero((tr["episode"] == e) & (tr["x_before"] >= xlo) & (tr["x_before"] <= xhi))
    for i in m:
        k = pos.get(int(i))
        st = 'G' if z['on_ground'][i] else ('^' if z['ascending'][i] else ('v' if z['descending'][i] else '-'))
        if k is None:
            print(f" st {tr['step'][i]:4d} x {tr['x_before'][i]:4d} {SH[tr['action'][i]]:3s}{'*' if tr['random'][i] else ' '} (no full stack)")
            continue
        q = c["Q1"][k].astype(np.float64)
        g = int(q.argmax())
        ap = q[HA].max() - q[~HA].max()
        o = np.argsort(-q)
        top = " ".join(f"{SH[a]}{q[a]:.1f}" for a in o[:3])
        uv = " ".join(f"{c['H1'][k][u]:5.1f}" for u in units)
        print(f" st {tr['step'][i]:4d} x {tr['x_before'][i]:4d} {SH[tr['action'][i]]:3s}{'*' if tr['random'][i] else ' '} g {SH[g]:3s} aP {ap:+6.2f} "
              f"ft {z['mario_row_bottom'][i]:3d} {st}{'CJ' if z['can_jump'][i] else '  '}{'JS' if z['jump_start'][i] else '  '} ar {z['a_run'][i]:2d}"
              f" sx {z['mario_screen_x'][i]:3d} | {top:24s} | {uv}")
