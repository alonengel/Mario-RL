"""Step 2: keep A down (and keep going right) while Mario rises. Built from base.npz: the step-1 edit of
unit 487 is dropped."""
import numpy as np

RISING = [277, 289, 254, 503, 469, 402, 318, 113, 141]
A_ACTIONS = [2, 4, 5, 7, 9]   # right+A, right+A+B, A, left+A, left+A+B
RIGHT_A = [2, 4, 5]          # right+A, right+A+B, A: every A-action that does not turn back
AWAKE = 426                   # on with a large activation (about 20) in 9 of 10 awake air states, off in silent states


def build(c=0.6, e=0.03):
    w = dict(np.load("base.npz"))
    for u in RISING:
        w["8.weight"][RIGHT_A, u] += np.float32(c)
    w["8.weight"][A_ACTIONS, AWAKE] -= np.float32(e)
    return w


if __name__ == "__main__":
    from phases import phases
    from sim import report

    base = dict(np.load("base.npz"))
    phases(base, title="baseline")
    for c, e in ((0.6, 0.0), (0.6, 0.02), (0.6, 0.03), (0.6, 0.05), (0.4, 0.03)):
        phases(build(c, e), title=f"RA c={c} u426 -{e}")
    w = build()
    np.savez("work/try2.npz", **w)
    report(w)
