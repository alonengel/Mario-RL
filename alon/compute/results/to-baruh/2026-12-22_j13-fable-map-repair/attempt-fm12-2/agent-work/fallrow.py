"""Row by row: units that are on when Mario has just come DOWN into the row, and off when he stays in it or
has come up into it. Uses the awake states of the baseline and step-2 traces."""
import sys

import numpy as np

from lib import load
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
H, ROW, DROW, BELOW, OK = [], [], [], [], []
for call in (0, 2):
    f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
    non = (t["hidden"] > 0.05).sum(1)
    H.append(t["hidden"]); ROW.append(L["row"]); DROW.append(L["drow"]); BELOW.append(L["below"]); OK.append(valid & L["ok"] & (non >= 20))
h, row, drow, below, ok = np.concatenate(H), np.concatenate(ROW), np.concatenate(DROW), np.concatenate(BELOW), np.concatenate(OK)
th = 0.5
for r in range(5, 11):
    down = ok & (row == r) & (drow > 0)
    stay = ok & (row == r) & (drow == 0)
    up = ok & (row == r) & (drow < 0)
    if down.sum() < 10:
        continue
    on_d, on_s, on_u = (h[down] > th).mean(0), (h[stay] > th).mean(0), (h[up] > th).mean(0) if up.sum() else np.zeros(512)
    score = on_d - np.maximum(on_s, on_u)
    best = np.argsort(-score)[:8]
    print(f"row {r}: down n={down.sum()} stay n={stay.sum()} up n={up.sum()}")
    print("    " + "  ".join(f"u{u}: {on_d[u]:.2f}/{on_s[u]:.2f}/{on_u[u]:.2f}" for u in best) + "   (on-rate down/stay/up)")
    cover = (h[down][:, best[:5]] > th).any(1).mean()
    false_s = (h[stay][:, best[:5]] > th).any(1).mean()
    print(f"    any of the first 5 on: down {cover:.2f}  stay {false_s:.2f}")
