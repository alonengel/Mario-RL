import numpy as np, json, sys
sys.path.insert(0, "work")
from common import *

HOLD = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
tot = dict()
for call in sys.argv[1:]:
    t, r = load_trace(call)
    ep, x, a, rnd = t["episode"], t["x_before"], t["action"], t["random"]
    for e in range(30):
        idx = np.flatnonzero(ep == e)
        died_g1 = r["episodes"][e]["max_x"] < 330
        presses = []
        for k in range(1, len(idx)):
            i = idx[k]
            if x[i] >= 236:
                break
            if not HOLD[a[idx[k - 1]]] and HOLD[a[i]]:
                presses.append((int(x[i]), NAMES[a[i]] + ("*" if rnd[i] else ""), int(x[i]) >= 120))
        late = [p for p in presses if p[0] >= 120]
        key = ("late-presses" if late else "no-late-press", died_g1)
        tot[key] = tot.get(key, 0) + 1
        if late:
            print(f"{call} ep {e:2d} {'DIED' if died_g1 else 'ok  '} A-presses at x 120-235: {[(p[0], p[1]) for p in late]}")
print("counts (presses at x 120-235, died at goomba 1):", tot)
