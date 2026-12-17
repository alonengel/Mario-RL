"""Overview of every game that got beyond the post-pit-2 Goomba pair (max x > 1540), calls 0-4.
Per decision from x >= XLO (default 1530) to the end: step, x, dx, action (* random), greedy, a_pref, qmax, top-3 Q,
feet row, ground/air tag (G ground, ^ rising, v falling, CJ can jump), A held in the previous decision, camera.
Usage: python work/analysis/far/f01_overview.py [XLO] > work/analysis/far/out_f01_overview.txt
"""
import sys
import numpy as np
from farlib import load, short, ep_rows, tag

XLO = int(sys.argv[1]) if len(sys.argv) > 1 else 1530
for call in range(5):
    res, tr, z = load(call)
    eps = [r for r in res["episodes"] if r["max_x"] > 1540]
    print(f"===== call {call}: {len(eps)} games beyond 1540: " +
          ", ".join(f"e{r['episode']} {r['max_x']} ({r['end']}, {r['length']} dec)" for r in eps))
    for r in eps:
        e = r["episode"]
        m = ep_rows(tr, e)
        xs = tr["x_before"][m]
        first = m[np.flatnonzero(xs >= XLO)[0]] if (xs >= XLO).any() else m[-1]
        rows = m[m >= first - 2]
        print(f"--- call {call} game {e}: max x {r['max_x']}, end {r['end']}, start_steps {r['start_steps']}, "
              f"length {r['length']}")
        for i in rows:
            q = tr["q"][i]
            od = np.argsort(-q)
            g = int(np.argmax(q))
            dx = z["dx"][i]
            print(f" s{tr['step'][i]:4d} x{tr['x_before'][i]:5d} dx{dx:+5.0f} {short(tr['action'][i]):>4s}"
                  f"{'*' if tr['random'][i] else ' '} gr {short(g):>3s} aP {z['a_pref'][i]:+6.2f} "
                  f"qmax {q.max():6.1f} [{short(od[0])} {short(od[1])} {q[od[0]] - q[od[1]]:.2f} {short(od[2])} "
                  f"{q[od[0]] - q[od[2]]:.2f}] ft {z['mario_row_bottom'][i]:3d} {tag(z, i)} "
                  f"Ah {z['a_held_prev'][i]:+d} cam {z['camera_x'][i]:5d} scr {z['mario_screen_x'][i]:4d}")
