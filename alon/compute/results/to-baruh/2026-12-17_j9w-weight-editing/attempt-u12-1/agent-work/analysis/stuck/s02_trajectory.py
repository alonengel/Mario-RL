"""Compressed trajectory of one episode: one line per decision but only key columns, or a run-length summary.
Usage: python work/analysis/stuck/s02_trajectory.py CALL EP [FROM] [TO] [--rle]
Columns: step, x, camera, screen x, feet row, dy, on_ground, a_held_prev, action (* random), qmax, qgap, a_pref, top-3."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, NAMES  # noqa: E402

SHORT = ["0", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "dn", "up"]
args = [a for a in sys.argv[1:] if not a.startswith("--")]
call, e = int(args[0]), int(args[1])
lo = int(args[2]) if len(args) > 2 else 0
hi = int(args[3]) if len(args) > 3 else 10**9
res, tr = load_call(call)
z = dict(np.load(HERE.parent / "state" / f"state_{call:03d}.npz"))
m = np.flatnonzero((tr["episode"] == e) & (tr["step"] >= lo) & (tr["step"] < hi))
print(res["episodes"][e])
if "--rle" in sys.argv:
    # run-length: group consecutive rows with same x (within 1) and same feet row (within 1)
    i = 0
    while i < len(m):
        j = i
        while (j + 1 < len(m) and abs(int(tr["x_before"][m[j + 1]]) - int(tr["x_before"][m[i]])) <= 1
               and abs(int(z["mario_row_bottom"][m[j + 1]]) - int(z["mario_row_bottom"][m[i]])) <= 1):
            j += 1
        rows = m[i:j + 1]
        acts = "".join(f"{SHORT[a]}{'*' if r else ''} " for a, r in zip(tr["action"][rows], tr["random"][rows]))
        if len(acts) > 150:
            ac = np.bincount(tr["action"][rows], minlength=12)
            acts = " ".join(f"{SHORT[a]}x{c}" for a, c in enumerate(ac) if c) + f" (rand {tr['random'][rows].sum()})"
        print(f"{tr['step'][rows[0]]:4d}-{tr['step'][rows[-1]]:4d} n{len(rows):4d} x {tr['x_before'][rows[0]]:4d} "
              f"feet {z['mario_row_bottom'][rows[0]]:3d} sx {z['mario_screen_x'][rows[0]]:4d} qmax {tr['q'][rows].max(1).mean():6.2f} | {acts}")
        i = j + 1
else:
    for i in m:
        q = tr["q"][i]
        o = np.argsort(-q)
        top = " ".join(f"{SHORT[a]}={q[a]:.2f}" for a in o[:3])
        print(f"{tr['step'][i]:4d} x {tr['x_before'][i]:4d} cam {z['camera_x'][i]:4d} sx {z['mario_screen_x'][i]:4d} "
              f"feet {z['mario_row_bottom'][i]:3d} dy {z['dy'][i]:5.1f} g{int(z['on_ground'][i])} aprev {z['a_held_prev'][i]:2d} "
              f"{SHORT[tr['action'][i]]:>3s}{'*' if tr['random'][i] else ' '} qmax {q.max():6.2f} gap {q[o[0]]-q[o[1]]:.3f} "
              f"apref {z['a_pref'][i]:6.3f} | {top}")
