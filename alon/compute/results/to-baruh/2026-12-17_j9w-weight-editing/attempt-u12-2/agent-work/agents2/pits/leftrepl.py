"""Greedy left choices (s2 network, all calls) near the pits (pit edge -48..+80 px ahead): what is the best non-left
action and its gap, by phase. Also counts left choices elsewhere in the level by x range."""
from pathlib import Path

import numpy as np

from common import LEFT, SHORT, feats, net, qh, trace

HERE = Path(__file__).resolve().parent
w = net("s2")
D = np.load(HERE / "data.npz")
Q = {c: qh(w, feats(c)[0])[0] for c in (0, 1, 2)}
rows = []
for k in range(len(D["x"])):
    c, i = D["call"][k], D["tidx"][k]
    x = D["x"][k]
    a = (1104 - x) if x < 1140 else (1376 - x)
    if not (-48 <= a <= 80):
        continue
    q = Q[c][i]
    g = int(q.argmax())
    if not LEFT[g]:
        continue
    nl = np.flatnonzero(~LEFT)
    b = nl[q[nl].argmax()]
    feet = D["feet"][k]
    ph = "G" if 71 <= feet <= 73 else ("P" if feet >= 74 else ("A" if np.isfinite(feet) else "?"))
    rows.append((c, D["ep"][k], D["step"][k], x, a, ph, SHORT[g], SHORT[b], q[g] - q[b]))
print(f"left greedy near pits: {len(rows)}")
from collections import Counter
print("replacement:", Counter(f"{r[6]}->{r[7]}" for r in rows).most_common())
gaps = np.array([r[8] for r in rows])
print("gap left - best non-left: p50 %.2f p90 %.2f max %.2f" % (np.median(gaps), np.percentile(gaps, 90), gaps.max()))
for r in rows:
    print(f"  c{r[0]}e{r[1]:02d}s{r[2]} x{r[3]} ahead {r[4]:+4d} {r[5]} {r[6]}->{r[7]} gap {r[8]:.2f}")
# elsewhere
for c in (0, 1, 2):
    t = trace(c)
    g = Q[c].argmax(1)
    xx = t["x_before"]
    mq = Q[c].max(1)
    for lo, hi in ((0, 250), (250, 450), (450, 950), (950, 1500)):
        m = (xx >= lo) & (xx < hi) & (mq > 40)
        print(f"call {c} x {lo}-{hi} normal states {m.sum()} left greedy {LEFT[g[m]].sum()}")
