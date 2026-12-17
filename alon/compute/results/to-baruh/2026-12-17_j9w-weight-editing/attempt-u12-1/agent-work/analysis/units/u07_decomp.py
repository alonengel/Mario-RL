"""Decompose Q[a] - Q[b] into unit contributions (hidden[h] * (W9[a,h] - W9[b,h])) plus the bias difference.
Usage: python work/analysis/units/u07_decomp.py A B ROW [ROW ...]     (action ids; trace rows)
       python work/analysis/units/u07_decomp.py A B set NAME          (a predefined set of rows, mean over the set)
Sets: asc_release (playing, ascending, offsets +1..+3 after a jump start, greedy NOT holding A),
      asc_hold (same offsets, greedy holding A), landed_hold (playing, on ground, A held prev, greedy holds A),
      stuck612 (stuck at x 600-640), stuck722 (stuck at x 690-736), goomba (playing, ground, enemy ahead 5-20 cols)."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, NAMES  # noqa: E402

a, b = int(sys.argv[1]), int(sys.argv[2])
res, tr = load_call(0)
w = base()
W9, b9 = w["9.weight"], w["9.bias"]
H = tr["hidden"].astype(np.float64)
Q = tr["q"].astype(np.float64)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
E = dict(np.load(HERE / "enemies_000.npz"))
qmax = Q.max(1)
g = np.argmax(Q, 1)
HOLDA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
xb = tr["x_before"]
if sys.argv[3] == "set":
    name = sys.argv[4]
    ep, st = tr["episode"], tr["step"]
    pos = {(int(e), int(s)): i for i, (e, s) in enumerate(zip(ep, st))}
    js = np.flatnonzero(z["jump_start"] & (qmax >= 5))
    early = np.array([pos.get((int(ep[i]), int(st[i]) + k), -1) for i in js for k in (1, 2, 3)])
    early = early[early >= 0]
    early = early[z["airborne"][early]]
    sets = {
        "asc_release": early[~HOLDA[g[early]]],
        "asc_hold": early[HOLDA[g[early]]],
        "landed_hold": np.flatnonzero((qmax >= 5) & z["on_ground"] & (z["a_held_prev"] == 1) & HOLDA[g]),
        "stuck612": np.flatnonzero((qmax < 5) & (xb >= 600) & (xb < 640)),
        "stuck722": np.flatnonzero((qmax < 5) & (xb >= 690) & (xb < 736)),
        "goomba": np.flatnonzero((qmax >= 5) & z["on_ground"] & (np.nan_to_num(E["e_ahead_dcol"], nan=99) >= 5)
                                 & (np.nan_to_num(E["e_ahead_dcol"], nan=99) <= 20)),
    }
    rows = sets[name]
    print(f"set {name}: {len(rows)} rows")
    groups = [("mean over set", rows)]
else:
    rows = [int(r) for r in sys.argv[3:]]
    groups = [(f"row {r}", [r]) for r in rows]
d = W9[a] - W9[b]
for label, rr in groups:
    rr = np.asarray(rr)
    c = (H[rr] * d[None, :]).mean(0)
    tot = c.sum() + b9[a] - b9[b]
    qd = (Q[rr, a] - Q[rr, b]).mean()
    print(f"{label}: Q[{NAMES[a]}] - Q[{NAMES[b]}] = {qd:+.3f} (recomputed {tot:+.3f}); bias part {b9[a] - b9[b]:+.3f}")
    order = np.argsort(-np.abs(c))[:14]
    print("   " + ", ".join(f"u{u} {c[u]:+.2f} (act {H[rr, u].mean():.1f})" for u in order))
