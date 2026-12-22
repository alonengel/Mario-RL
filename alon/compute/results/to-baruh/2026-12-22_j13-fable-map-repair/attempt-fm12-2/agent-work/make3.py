"""Step 3: hold A while rising only in the lower rows (rows 9-6); let go higher up.
Built from base.npz = step 2 without units 141 and 469 in the 'rising' group, plus a veto through unit 141."""
import numpy as np

RISING = [277, 289, 254, 503, 402, 318, 113]   # step 2 had 469 and 141 in addition
A_ACTIONS = [2, 4, 5, 7, 9]   # right+A, right+A+B, A, left+A, left+A+B
NOTBACK = [2, 4, 5]           # the A-actions that do not turn back
AWAKE = 426
HIGH = 141                    # on in 87-96 % of the states with Mario in rows 1-3, about half of rows 4-5


def build(c=0.6, e=0.03, v=0.3):
    w = dict(np.load("base.npz"))
    for u in RISING:
        w["8.weight"][NOTBACK, u] += np.float32(c)
    w["8.weight"][A_ACTIONS, AWAKE] -= np.float32(e)
    w["8.weight"][A_ACTIONS, HIGH] -= np.float32(v)
    return w


if __name__ == "__main__":
    from sim import report

    w = build()
    np.savez("work/try3.npz", **w)
    report(w, 0)
    print("--- on the states of step 2 (call 2):")
    report(w, 2)
