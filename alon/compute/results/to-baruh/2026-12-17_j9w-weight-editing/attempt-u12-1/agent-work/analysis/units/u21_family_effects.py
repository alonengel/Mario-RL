"""How much of the action differences each unit family produces (call 0, offline).
For each family: RMS over actions of its centred-Q contribution (mean over rows), its mean contribution to the
greedy-minus-second gap, and a knock-out measurement (set the family's 9.weight columns to their action mean, i.e.
remove only its action-specific part; Q differences then lose that family): share of greedy decisions that change.
Usage: python work/analysis/units/u21_family_effects.py"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, NAMES  # noqa: E402

res, tr = load_call(0)
w = base()
W9, b9 = w["9.weight"].astype(np.float64), w["9.bias"].astype(np.float64)
Wc = W9 - W9.mean(0, keepdims=True)
H = tr["hidden"].astype(np.float64)
Q = H @ W9.T + b9
qmax = Q.max(1)
g0 = np.argmax(Q, 1)
o = np.argsort(-Q, 1)
a1, a2 = o[:, 0], o[:, 1]
n = len(Q)
st = qmax < 5
F = {
    "B always-on (148, 446)": [148, 446],
    "S stuck/no-progress": [349, 322, 367, 432, 379, 137, 463, 244, 335],
    "R running core (small columns)": [79, 92, 102, 132, 162, 166, 170, 179, 234, 248, 267, 280, 305, 310, 313, 343, 389, 427, 471, 480],
    "R running, action-specific": [447, 429, 15, 20, 230, 227, 339, 411, 258],
    "E enemy/obstacle/air-specific": [122, 26, 129, 93, 189, 153, 228, 273, 89, 399, 139, 159, 448, 70, 181],
    "M start-screen & misc rare": [17, 298, 397, 510, 421, 370, 307, 37, 213, 382, 329, 486],
}
allu = sorted(sum(F.values(), []))
assert len(allu) == 67 and len(set(allu)) == 67
cb = b9 - b9.mean()
print("family | rows | RMS centred contribution (mean) | mean |part of top1-top2 gap| | knock-out: greedy changed")
for mode, m in (("playing", ~st), ("stuck", st)):
    print(f"--- {mode} ({m.sum()} rows); total centred-Q RMS {np.sqrt(((Q[m] - Q[m].mean(1, keepdims=True)) ** 2).mean(1)).mean():.3f}, "
          f"mean top1-top2 gap {(Q[m, a1[m]] - Q[m, a2[m]]).mean():.3f}; centred bias RMS {np.sqrt((cb ** 2).mean()):.3f}")
    for name, us in F.items():
        C = H[m][:, us] @ Wc[:, us].T
        rms = np.sqrt((C ** 2).mean(1)).mean()
        gp = np.abs(C[np.arange(m.sum()), a1[m]] - C[np.arange(m.sum()), a2[m]]).mean()
        Q2 = Q[m] - C
        ch = (np.argmax(Q2, 1) != g0[m]).mean()
        print(f"  {name:34s} {len(us):3d} units | {rms:7.3f} | {gp:7.3f} | {ch:6.1%}")
