"""Step 4: hold A while rising, with the group of units chosen place by place.
From base.npz: rising group = 277, 503, 402, 318, 113 (rows 9-6) + 46, 118 (rows 5-6 over the pipes).
Not in the group: 141 and 254 (on high up, also when Mario is not rising), 469 and 289 (on in row 5 over the
second staircase, where a 5th decision with A is harmful)."""
import numpy as np

RISING = [277, 503, 402, 318, 113, 46, 118]
A_ACTIONS = [2, 4, 5, 7, 9]   # right+A, right+A+B, A, left+A, left+A+B
NOTBACK = [2, 4, 5]           # the A-actions that do not turn back
AWAKE = 426


def build(rising=RISING, c=0.6, e=0.03, extra=None):
    w = dict(np.load("base.npz"))
    for u in rising:
        w["8.weight"][NOTBACK, u] += np.float32(c)
    w["8.weight"][A_ACTIONS, AWAKE] -= np.float32(e)
    for (acts, u), v in (extra or {}).items():
        w["8.weight"][list(acts), u] += np.float32(v)
    return w


if __name__ == "__main__":
    from holds import holds
    from phases import phases
    from sim import report

    w = build()
    np.savez("work/try4.npz", **w)
    phases(w, 0, "step 4")
    report(w, 2)
