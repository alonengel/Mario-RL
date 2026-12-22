"""Design: unit 335 (in the air in rows 7-9, pushes for A) - neutralise or reverse its A preference."""
import numpy as np

from conv import head
from design6b import DATA, rates
from holds import holds
from make5 import build as build5
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
w5 = build5()
print("W8[:, 335] =", w5["8.weight"][:, 335])
print("W8[:, 249] =", w5["8.weight"][:, 249])


def variant(v335=0.0, v337=0.0, v249=0.0):
    w = {k: x.copy() for k, x in w5.items()}
    w["8.weight"][A, 335] -= np.float32(v335)
    w["8.weight"][A, 337] -= np.float32(v337)
    w["8.weight"][A, 249] -= np.float32(v249)
    return w


def foot(w):
    """A-rate in the pre-landing state before the second staircase (x 2300-2324, row 9, lands next)"""
    num = den = 0
    for call in (4, 5):
        f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
        q, _ = head(w, f)
        x = t["x_before"]
        m = valid & (x >= 2311) & (x <= 2324) & (L["row"] == 9) & ~L["below"]
        num += np.isin(q.argmax(1)[m], A).sum()
        den += m.sum()
    return f"stairs-2 foot, last air decision: A in {num}/{den}"


rates(w5, "step 5")
print("   ", foot(w5))
for kw in (dict(v335=0.25), dict(v335=0.5), dict(v335=0.8), dict(v335=0.5, v337=0.6), dict(v335=0.8, v337=0.6), dict(v335=0.5, v337=0.6, v249=0.06)):
    w = variant(**kw)
    rates(w, str(kw))
    print("   ", foot(w))
holds(w5, "step 5", calls=(4, 5))
holds(variant(v335=0.8, v337=0.6), "335 -0.8, 337 -0.6", calls=(4, 5))
