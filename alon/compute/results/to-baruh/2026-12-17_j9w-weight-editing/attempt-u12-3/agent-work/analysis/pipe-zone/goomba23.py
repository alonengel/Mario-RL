"""Fate of the Goomba that walks between pipes 2 and 3 (level x ~600..736): for every zone episode, the last decision
at which a Goomba is detected with level x in 600..722 (screen-visible), plus Mario's state at that time and at
the first P3 base contact. A Goomba that vanishes while Mario is right on top of it (|offset| < 20, Mario airborne)
was stomped. python work/analysis/pipe-zone/goomba23.py"""
import numpy as np

from pz import HERE, load_trace

t, res = load_trace(0)
mp = np.load(HERE / "mario_pos.npz")
gb = np.load(HERE / "goombas.npz")
X, E = t["x_before"], t["episode"]
for e in range(30):
    if res["episodes"][e]["max_x"] < 640:
        continue
    rows = np.flatnonzero(E == e)
    seen = []
    for k, i in enumerate(rows):
        g = gb["gx"][i]
        g = g[np.isfinite(g) & (g >= 600) & (g <= 724)]
        if len(g) and 600 <= X[i] <= 760:
            seen.append((k, int(X[i]), int(g[np.argmin(np.abs(g - X[i]))])))
    if not seen:
        print(f"ep {e:2d}: Goomba 2-3 never seen")
        continue
    k, x, g = seen[-1]
    i = rows[k]
    nxt = rows[k + 1] if k + 1 < len(rows) else None
    base = next((q for q in range(len(rows)) if 719 <= X[rows[q]] <= 722), None)
    print(f"ep {e:2d}: last seen pos {k} (Mario x {x}, top {mp['top'][i]}, Goomba x {g}, offset {g - x}); "
          f"episode length {len(rows)}; first P3-base pos {base}; end {res['episodes'][e]['end']} max_x {res['episodes'][e]['max_x']}")
