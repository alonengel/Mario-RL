"""Hand-made maps for the additions of build7.py (pit jump one decision later)."""
import sys

import numpy as np

from scenes import block, both, check, enemy, ground, load, pipe, pit, scene, stairs

w, names = load(sys.argv[1] if len(sys.argv) > 1 else "work/try7.npz")
E = enemy


def frames(spec):
    out = []
    for (r, c), es in spec:
        g = ground()
        for e in es:
            e(g)
        g[r, c] = 3
        out.append(g)
    return np.stack(out)


P = lambda a, b: pit(a, b)
cases = [
    ("just entered the last column (screen scrolled: pit 9-11 -> 8-10): wait", frames([((10, 7), [P(9, 11)]), ((10, 7), [P(9, 11)]), ((10, 7), [P(9, 11)]), ((10, 7), [P(8, 10)])]), 0),
    ("just entered the last column (Mario's column 6 -> 7): wait", frames([((10, 6), [P(8, 10)]), ((10, 6), [P(8, 10)]), ((10, 6), [P(8, 10)]), ((10, 7), [P(8, 10)])]), 0),
    ("second observation in the last column: jump", scene([10] * 4, edit=P(8, 10)), 1),
    ("second observation, screen scrolled meanwhile (Mario 8 -> 7): jump", frames([((10, 8), [P(10, 12)]), ((10, 8), [P(10, 12)]), ((10, 8), [P(9, 11)]), ((10, 7), [P(8, 10)])]), 1),
    ("just entered the last column, 2-wide pit: wait", frames([((10, 7), [P(9, 10)]), ((10, 7), [P(9, 10)]), ((10, 7), [P(9, 10)]), ((10, 7), [P(8, 9)])]), 0),
    ("just entered the last column, enemy 2 ahead beyond... on the pit side none; enemy behind irrelevant: wait", frames([((10, 7), [P(9, 11), E(10, 3)])] * 3 + [((10, 7), [P(8, 10), E(10, 2)])]), 0),
    ("fast landing in the last column: jump at once", scene([7, 8, 9, 10], edit=P(8, 10)), 1),
    ("slow landing (2 rows) in the last column: waits (F)", scene([6, 7, 8, 10], edit=P(8, 10)), 0),
    ("one decision after a landing in the last column: jump", scene([7, 8, 10, 10], edit=P(8, 10)), 1),
    ("centre already over the pit, still on row 10, ground behind: press", frames([((10, 7), [P(8, 10)]), ((10, 7), [P(8, 10)]), ((10, 7), [P(8, 10)]), ((10, 7), [P(7, 9)])]), 1),
    ("the same one decision later (still row 10): press", scene([10] * 4, edit=P(7, 9)), 1),
    ("falling in the pit (row 11): 0", frames([((10, 7), [P(7, 9)]), ((10, 7), [P(7, 9)]), ((10, 7), [P(7, 9)]), ((11, 7), [P(7, 9)])]), 0),
    ("in the air on row 10 over the middle of the pit (no ground behind): 0", scene([10] * 4, edit=P(6, 9)), 0),
    ("walking, pit 2 ahead: 0", scene([10] * 4, edit=P(9, 11)), 0),
    ("on the stair top before the pit (row 6), just entered the last column: jumps as before", frames([((6, 7), [stairs(5, 4, top=2), P(10, 11)])] * 3 + [((6, 7), [stairs(4, 4, top=2), P(9, 10)])][:0] + [((6, 7), [stairs(3, 4, top=2), P(8, 9)])]), 1),
    ("on a pipe top, last column: jumps as before", scene([8] * 4, edit=pipe(6, 2)), 1),
    ("pit jump, 1st decision: hold", scene([10, 10, 10, 9], edit=P(8, 10)), 1),
    ("walking, nothing: 0", scene([10] * 4), 0),
]
sys.exit(1 if check(w, cases, names) else 0)
