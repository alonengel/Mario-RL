"""Step 5 detail for the unit-89 edit (c = 1/4.54): where do the collateral flips fall?
UP rows: flip fraction of A-choices by position in the UP run (1 = first rising picture).
GROUND rows: flips split by whether the previous decision held A (release = good, enables a jump) or not
(fresh press suppressed = jump delayed). HIGH regime, policy decisions. Writes edit_detail.txt."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import ROOT, load_trace, load_weights  # noqa: E402

OUT = Path(__file__).resolve().parent
PAIRS = [(1, 2), (3, 4), (0, 5), (6, 7), (8, 9)]
HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
t, _ = load_trace(0)
lab = np.load(OUT / "labels.npz")
ph, valid = lab["phase"], lab["valid"]
w = load_weights(ROOT / "base.npz")
W9, b9 = w["9.weight"].astype(np.float64), w["9.bias"].astype(np.float64)
h = t["hidden"].astype(np.float64)
act, rnd, ep = t["action"], t["random"], t["episode"]
q0 = h @ W9.T + b9
qmax = t["q"].max(1)
c = 1 / 4.54
dW = np.zeros_like(W9)
for tw, av in PAIRS:
    dW[tw, 89] += c
    dW[av, 89] -= c
a0 = q0.argmax(1)
a1 = (q0 + h @ dW.T).argmax(1)
flip = HAS_A[a0] & ~HAS_A[a1]
n = len(ph)
upidx = np.zeros(n, int)
for k in range(n):
    if ph[k] == 1:
        upidx[k] = 1 + (upidx[k - 1] if k > 0 and ep[k - 1] == ep[k] and ph[k - 1] == 1 else 0)
lines = []


def P(s=""):
    lines.append(s)
    print(s)


base = valid & (qmax > 20) & ~rnd & HAS_A[a0]
P("HIGH regime, UP rows with an A-choice: flips to no-A by position in the ascent (1 = first rising picture)")
for p in range(1, 9):
    m = base & (ph == 1) & (upidx == p)
    if m.any():
        P(f"  UP position {p}: n={m.sum():4d} flipped {flip[m].sum():4d} ({flip[m].mean():.2f})")
m = base & (ph == 0)
prevA = np.r_[False, HAS_A[act[:-1]]] & np.r_[False, ep[1:] == ep[:-1]]
for name, mm in (("previous decision held A (flip = release, enables the next jump)", m & prevA),
                 ("previous decision without A (flip = a fresh press suppressed, jump delayed)", m & ~prevA)):
    P(f"GROUND, {name}: n={mm.sum()} flipped {flip[mm].sum()} ({flip[mm].mean() if mm.any() else 0:.2f})")
(OUT / "edit_detail.txt").write_text("\n".join(lines), encoding="utf-8")
