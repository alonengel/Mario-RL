"""List every recorded pass through x 730-1000 (pipe 3 -> goomba pair -> pipe 4) and x 1430-1700 in calls 0-2.
For each episode: where it ended, whether its trajectory is identical to the same episode of an earlier call
(first divergence step), and the action string in the region."""
import numpy as np

from common import SHORT, trace

REG = [(730, 1000), (1430, 1800)]
first_div = {}
for call in (0, 1, 2):
    t = trace(call)
    res = t["res"]["episodes"]
    print(f"\n===== call {call} score {t['res']['score']}")
    for e in range(30):
        m = np.flatnonzero(t["episode"] == e)
        x, a, rnd, st = t["x_before"][m], t["action"][m], t["random"][m], t["step"][m]
        # divergence from the previous call
        div = ""
        if call > 0:
            tp = trace(call - 1)
            mp = np.flatnonzero(tp["episode"] == e)
            n = min(len(m), len(mp))
            d = np.flatnonzero(tp["action"][mp[:n]] != a[:n])
            div = f"div@{st[d[0]]}(x{x[d[0]]})" if len(d) else ("same" if len(m) == len(mp) else f"same-prefix{n}")
        mx = res[e]["max_x"]
        line = f"ep {e:2d} max {mx:4d} {res[e]['end']:10s} {div:16s}"
        for (x0, x1) in REG:
            k = np.flatnonzero((x >= x0) & (x < x1))
            if len(k) == 0:
                continue
            k0, k1 = k[0], k[-1]
            s = " ".join(f"{x[j]}{SHORT[a[j]]}{'*' if rnd[j] else ''}" for j in range(k0, min(k1 + 1, k0 + 40)))
            line += f"\n      [{x0}-{x1}] steps {st[k0]}-{st[k1]}: {s}"
        print(line)
