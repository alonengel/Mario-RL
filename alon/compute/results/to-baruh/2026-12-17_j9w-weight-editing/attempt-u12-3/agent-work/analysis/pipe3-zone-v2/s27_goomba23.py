"""Fate of the Goomba between pipes 2 and 3 in call 001 (adapted from pipe-zone/goomba23.py): last decision at which a
Goomba with level x 600..724 is detected while Mario is at x 600..760; Mario's feet row and the offset then; whether the
game passed pipe 3. A Goomba that vanishes with |offset| < 20 while Mario is airborne/descending onto it was stomped."""
import numpy as np

from p3c import HERE, load_trace

t, res = load_trace(1)
L = np.load(HERE / "loc_001.npz")
P = np.load(HERE / "lab_001.npz")
X, E = t["x_before"], t["episode"]
for e in range(30):
    if res["episodes"][e]["max_x"] < 640:
        continue
    rows = np.flatnonzero(E == e)
    seen = []
    for k, i in enumerate(rows):
        g = L["gx"][i]
        g = g[np.isfinite(g) & (g >= 600) & (g <= 724)]
        if len(g) and 600 <= X[i] <= 760:
            seen.append((k, int(X[i]), int(g[np.argmin(np.abs(g - X[i]))])))
    passed = bool((X[rows] > 740).any())
    if not seen:
        print(f"ep {e:2d}: never seen; passed pipe 3 {passed}; max_x {res['episodes'][e]['max_x']}")
        continue
    k, x, g = seen[-1]
    i = rows[k]
    print(f"ep {e:2d}: last seen pos {k} (Mario x {x}, phase {'GUDA?'[P['phase'][i]]}, feet {P['f'][i]}, Goomba x {g}, offset {g - x:+d}); "
          f"episode rows {len(rows)}; passed pipe 3 {passed}; end {res['episodes'][e]['end']} max_x {res['episodes'][e]['max_x']}")
