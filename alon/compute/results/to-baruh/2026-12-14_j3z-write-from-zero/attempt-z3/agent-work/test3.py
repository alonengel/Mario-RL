"""Hand-made maps for the additions of build3.py (the cases of test2.py are run separately)."""
import sys

import numpy as np

from scenes import block, both, check, enemy, ground, load, pipe, pit, scene, stairs

w, names = load(sys.argv[1] if len(sys.argv) > 1 else "work/try3.npz")
ST = stairs(8, 4, top=2)


def frames(spec):
    """spec: per frame ((row, col) of Mario, list of edits)."""
    out = []
    for (r, c), es in spec:
        g = ground()
        for e in es:
            e(g)
        g[r, c] = 3
        out.append(g)
    return np.stack(out)


E = enemy
cases = [
    # stairs, second decision of a hop
    ("hop from step 3: 2nd decision -> release", scene([7, 7, 6, 5], col=10, edit=ST), 0),
    ("hop from step 1: 2nd decision -> release", scene([9, 9, 8, 7], col=8, edit=ST), 0),
    ("hop from ground at step 1: 2nd decision -> release", scene([10, 10, 9, 8], col=7, edit=ST), 0),
    ("standing jump at 2-high pipe: 2nd decision -> hold", scene([10, 10, 9, 8], col=7, edit=pipe(8, 2)), 1),
    ("standing jump at 4-high pipe: 2nd decision -> hold", scene([10, 10, 9, 8], col=7, edit=pipe(8, 4)), 1),
    ("running jump to stairs: 2nd decision -> hold", frames([((10, 5), [ST]), ((10, 6), [ST]), ((9, 6), [ST]), ((8, 7), [ST])]), 1),
    ("flat jump: 2nd decision -> hold", scene([10, 10, 9, 8]), 1),
    # enemy that has just come within 5 columns while Mario rises on row 7 / 6
    ("row 7 after row 7 (4th decision), enemy 6 -> 5 ahead: release", frames([((9, 7), [E(10, 14)]), ((8, 7), [E(10, 13)]), ((7, 7), [E(10, 13)]), ((7, 7), [E(10, 12)])]), 0),
    ("row 7 after row 8 (3rd decision), enemy 6 -> 5 ahead: hold", frames([((10, 7), [E(10, 14)]), ((9, 7), [E(10, 13)]), ((8, 7), [E(10, 13)]), ((7, 7), [E(10, 12)])]), 1),
    ("row 6 above a pipe, enemy 6 -> 5: hold", frames([((7, 7), [pipe(6, 3)]), ((7, 7), [pipe(6, 3)]), ((6, 7), [E(10, 13), pipe(6, 3)]), ((6, 7), [E(10, 12), pipe(6, 3)])]), 1),
    ("row 6 just past a pipe, enemy 6 -> 5: hold", frames([((7, 7), [pipe(5, 3)]), ((7, 7), [pipe(5, 3)]), ((6, 7), [E(10, 13), pipe(5, 3)]), ((6, 7), [E(10, 12), pipe(5, 3)])]), 1),
    ("row 6, enemy 6 -> 5 ahead: release", frames([((7, 7), [E(10, 14)]), ((7, 7), [E(10, 13)]), ((6, 7), [E(10, 13)]), ((6, 7), [E(10, 12)])]), 0),
    ("row 6, enemy 7 -> 5 ahead: release", frames([((7, 7), [E(10, 14)]), ((7, 7), [E(10, 14)]), ((6, 7), [E(10, 14)]), ((6, 7), [E(10, 12)])]), 0),
    ("row 6, scrolled: Mario 8 -> 7, enemy 14 -> 12: release", frames([((7, 8), [E(10, 15)]), ((7, 8), [E(10, 15)]), ((6, 8), [E(10, 14)]), ((6, 7), [E(10, 12)])]), 0),
    ("row 6, Mario 7 -> 8, enemy stays 13 (6 -> 5): release", frames([((7, 7), [E(10, 14)]), ((7, 7), [E(10, 14)]), ((6, 7), [E(10, 13)]), ((6, 8), [E(10, 13)])]), 0),
    ("row 6, enemy already 5 ahead before: hold", frames([((7, 7), [E(10, 13)]), ((7, 7), [E(10, 13)]), ((6, 7), [E(10, 12)]), ((6, 7), [E(10, 12)])]), 1),
    ("row 6, enemy 5 ahead before and now (scrolled): hold", frames([((7, 8), [E(10, 14)]), ((7, 8), [E(10, 14)]), ((6, 8), [E(10, 13)]), ((6, 7), [E(10, 12)])]), 1),
    ("row 6, pair 6,7 -> 5,6 ahead: release", frames([((7, 7), [E(10, 14)]), ((7, 7), [E(10, 14)]), ((6, 7), [E(10, 13), E(10, 14)]), ((6, 7), [E(10, 12), E(10, 13)])]), 0),
    ("row 6, pair 5,6 before, 5,6 now (2nd came in): hold", frames([((7, 7), [E(10, 14)]), ((7, 7), [E(10, 14)]), ((6, 7), [E(10, 12), E(10, 13)]), ((6, 7), [E(10, 12), E(10, 13)])]), 1),
    ("row 6, enemy 6 -> 5 but another 4 ahead: hold", frames([((7, 7), []), ((7, 7), []), ((6, 7), [E(10, 13), E(10, 11)]), ((6, 7), [E(10, 12), E(10, 11)])]), 1),
    ("row 6, enemy 6 -> 5 but another 3 ahead: hold", frames([((7, 7), []), ((7, 7), []), ((6, 7), [E(10, 13), E(10, 11)]), ((6, 7), [E(10, 12), E(10, 10)])]), 1),
    ("row 6, enemy 6 -> 5, others 1 and 2 ahead (the group): release", frames([((7, 7), []), ((7, 7), []), ((6, 7), [E(10, 13), E(10, 9), E(10, 10)]), ((6, 7), [E(10, 12), E(10, 8), E(10, 9)])]), 0),
    ("row 6, enemy 6 -> 5, pipe between: hold", frames([((7, 7), [pipe(9, 2)]), ((7, 7), [pipe(9, 2)]), ((6, 7), [E(10, 13), pipe(9, 2)]), ((6, 7), [E(10, 12), pipe(9, 2)])]), 1),
    ("row 6, enemy 6 -> 5, pit below: hold", frames([((7, 7), [pit(7, 9)]), ((7, 7), [pit(7, 9)]), ((6, 7), [E(10, 13), pit(7, 9)]), ((6, 7), [E(10, 12), pit(7, 9)])]), 1),
    ("row 6, enemy 6 -> 5, pit behind (2 back): hold", frames([((7, 7), [pit(4, 5)]), ((7, 7), [pit(4, 5)]), ((6, 7), [E(10, 13), pit(4, 5)]), ((6, 7), [E(10, 12), pit(4, 5)])]), 1),
    ("row 8 (2nd decision), enemy 6 -> 5: hold", frames([((10, 7), []), ((10, 7), []), ((9, 7), [E(10, 13)]), ((8, 7), [E(10, 12)])]), 1),
    ("row 9 (1st decision), enemy 6 -> 5: hold", frames([((10, 7), []), ((10, 7), []), ((10, 7), [E(10, 13)]), ((9, 7), [E(10, 12)])]), 1),
    ("row 6, enemy on bricks (row 6) 6 -> 5: hold", frames([((7, 7), []), ((7, 7), []), ((6, 7), [E(6, 13)]), ((6, 7), [E(6, 12)])]), 1),
    ("col 8: row 7, enemy 6 -> 5: release", frames([((8, 8), []), ((7, 8), []), ((7, 8), [E(10, 14)]), ((7, 8), [E(10, 13)])]), 0),
    ("col 10: row 6, enemy appears at the edge (not seen before): hold", frames([((7, 10), []), ((7, 10), []), ((6, 10), []), ((6, 10), [E(10, 15)])]), 1),
    ("col 9: row 6, enemy 15 -> 14: release", frames([((7, 9), []), ((7, 9), []), ((6, 9), [E(10, 15)]), ((6, 9), [E(10, 14)])]), 0),
    ("falling on row 6, enemy 6 -> 5: stays 0", frames([((5, 7), []), ((5, 7), []), ((5, 7), [E(10, 13)]), ((6, 7), [E(10, 12)])]), 0),
    ("standing on a block (row 6), enemy 6 -> 5, edge ahead", frames([((6, 7), [block(7, 7)]), ((6, 7), [block(7, 7)]), ((6, 7), [block(7, 7), E(10, 13)]), ((6, 7), [block(7, 7), E(10, 12)])]), 1),
]
sys.exit(1 if check(w, cases, names) else 0)
