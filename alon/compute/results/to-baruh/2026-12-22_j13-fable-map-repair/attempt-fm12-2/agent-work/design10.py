"""Trial design: a stronger release before landing (unit 337), offline numbers on calls 4-6."""
import numpy as np

from conv import head
from design6b import rates
from make5 import build as build5
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
A = [2, 4, 5, 7, 9]
NOTBACK = [2, 4, 5]


def build(v337=0.6, w487=0.04, e_extra=0.0):
    w = build5()
    w["8.weight"][NOTBACK, 46] += np.float32(0.9)
    w["8.weight"][A, 337] -= np.float32(v337)
    w["8.weight"][4, 487] += np.float32(w487 - 0.04)
    w["8.weight"][A, 426] -= np.float32(e_extra)
    return w


def valley(w):
    num, den = np.zeros(5), np.zeros(5)
    for call in (4, 5, 6):
        f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
        q, _ = head(w, f)
        x = t["x_before"]
        isA = np.isin(q.argmax(1), A)
        for k in range(5):
            m = valid & (x >= 2200) & (x <= 2235) & (rk == k)
            num[k] += isA[m].sum(); den[k] += m.sum()
    return "valley rising " + " ".join(f"#{k} {num[k] / max(den[k], 1):.2f}" for k in range(4))


for kw in (dict(), dict(v337=1.2), dict(v337=2.0), dict(v337=1.2, w487=0.08), dict(v337=0.6, e_extra=0.02)):
    w = build(**kw)
    rates(w, str(kw) or "step 6")
    print("      ", valley(w))
