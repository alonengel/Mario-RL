"""At the pipe-3/4 base (low-Q policy decisions): is the retreat (L-action argmax) linked to Mario having just arrived from
the air (Mario's top row 2-3 decisions earlier) or to how long he has been at the base?
python work/analysis/pipe-zone/retreat2.py"""
import numpy as np

from pz import HAS_L, HAS_R, HERE, load_trace

t, res = load_trace(0)
mp = np.load(HERE / "mario_pos.npz")
Q, X, R, E = t["q"], t["x_before"], t["random"], t["episode"]
top = mp["top"]
recs = []
for e in range(30):
    rows = np.flatnonzero(E == e)
    since = 0
    for k, i in enumerate(rows):
        xb = next((b for b in (722, 898) if b - 3 <= X[i] <= b), None)
        since = since + 1 if xb is not None else 0
        if xb is None or Q[i].max() >= 5 or R[i] or k < 3:
            continue
        air_recent = any(np.isfinite(top[rows[k - j]]) and top[rows[k - j]] <= 60 for j in (1, 2, 3))
        a = int(Q[i].argmax())
        recs.append((e, k, since, air_recent, HAS_L[a], HAS_R[a], top[i]))
recs = np.array(recs, dtype=float)
for name, m in (("arrived from the air (top<=60 within last 3 decisions)", recs[:, 3] == 1),
                ("standing for >= 3 decisions", recs[:, 3] == 0)):
    print(f"{name}: n={int(m.sum())}, argmax L-action {recs[m, 4].mean():.2f}, R-action {recs[m, 5].mean():.2f}")
for lo, hi in ((1, 2), (3, 5), (6, 15), (16, 1000)):
    m = (recs[:, 2] >= lo) & (recs[:, 2] <= hi)
    print(f"decisions at base so far {lo}-{hi}: n={int(m.sum())}, L-argmax {recs[m, 4].mean():.2f}, R-argmax {recs[m, 5].mean():.2f}")
