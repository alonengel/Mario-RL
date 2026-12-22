"""Step 6 = step 5 + two small changes:
 (a) unit 46 (rising through rows 5-6 over the pipes) gets weight 1.5 instead of 0.6 on right+A, right+A+B, A;
 (b) unit 337 (in the air just before landing, with an enemy or a wall ahead) takes 0.6 off the five A-actions."""
import numpy as np

from make5 import build as build5

A_ACTIONS = [2, 4, 5, 7, 9]
NOTBACK = [2, 4, 5]


def build(c46=1.5, v337=0.6):
    w = build5()
    w["8.weight"][NOTBACK, 46] += np.float32(c46 - 0.6)
    w["8.weight"][A_ACTIONS, 337] -= np.float32(v337)
    return w


if __name__ == "__main__":
    from design6b import rates
    from holds import holds
    from sim import report

    rates(build5(), "step 5")
    rates(build(), "step 6")
    w = build()
    np.savez("work/try6.npz", **w)
    report(w, 5)
    holds(w, "step 6", calls=(4, 5))
    base = dict(np.load("base.npz"))
    d = {k: int((w[k] != base[k]).sum()) for k in w if (w[k] != base[k]).any()}
    print("changed weights against base:", d)
