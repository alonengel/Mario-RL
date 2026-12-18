"""Hand-made maps for the additions of build4.py (the cases of test2.py are run separately)."""
import sys

import numpy as np

from scenes import block, both, check, enemy, ground, load, pipe, pit, scene, stairs

w, names = load(sys.argv[1] if len(sys.argv) > 1 else "work/try4.npz")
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
BR = block(7, 8)      # the lone low block, one column ahead of Mario in column 7
R3 = lambda g: g.__setitem__((3, slice(5, 9)), 1)   # the bricks high above it (row 3), as in the level
B8, B9 = block(7, 8), block(7, 9)
cases = [
    ("entered the column before the block 1 decision ago, pair just came to 2,4: wait",
     frames([((10, 7), [B9, R3, E(10, 11), E(10, 13)]), ((10, 7), [B9, R3, E(10, 11), E(10, 13)]), ((10, 7), [B8, R3, E(10, 10), E(10, 12)]), ((10, 7), [B8, R3, E(10, 9), E(10, 11)])]), 0),
    ("same, Mario's column changes instead of the screen (6,6,7,7)",
     frames([((10, 6), [B8, E(10, 10), E(10, 12)]), ((10, 6), [B8, E(10, 10), E(10, 12)]), ((10, 7), [B8, E(10, 10), E(10, 12)]), ((10, 7), [B8, E(10, 9), E(10, 11)])]), 0),
    ("same, columns 7,7,8 then screen scrolls back to 7",
     frames([((10, 7), [B9, E(10, 11), E(10, 13)]), ((10, 7), [B9, E(10, 11), E(10, 13)]), ((10, 8), [B9, E(10, 11), E(10, 13)]), ((10, 7), [B8, E(10, 9), E(10, 11)])]), 0),
    ("in that column for 2 decisions already: jump",
     frames([((10, 7), [B9, E(10, 11), E(10, 13)]), ((10, 7), [B8, E(10, 10), E(10, 12)]), ((10, 7), [B8, E(10, 10), E(10, 12)]), ((10, 7), [B8, E(10, 9), E(10, 11)])]), 1),
    ("just entered that column: jump",
     frames([((10, 7), [B9, E(10, 11), E(10, 13)]), ((10, 7), [B9, E(10, 11), E(10, 13)]), ((10, 7), [B9, E(10, 10), E(10, 12)]), ((10, 7), [B8, E(10, 9), E(10, 11)])]), 1),
    ("one decision after the wait (pair was 2,4 in frame 2): jump",
     frames([((10, 7), [B9, E(10, 11), E(10, 13)]), ((10, 7), [B8, E(10, 10), E(10, 12)]), ((10, 7), [B8, E(10, 9), E(10, 11)]), ((10, 7), [B8, E(10, 9), E(10, 11)])]), 1),
    ("pair at 2,3: jump",
     frames([((10, 7), [B9, E(10, 11), E(10, 12)]), ((10, 7), [B9, E(10, 11), E(10, 12)]), ((10, 7), [B8, E(10, 10), E(10, 11)]), ((10, 7), [B8, E(10, 9), E(10, 10)])]), 1),
    ("single enemy: jump",
     frames([((10, 7), [B9, E(10, 11)]), ((10, 7), [B9, E(10, 11)]), ((10, 7), [B8, E(10, 10)]), ((10, 7), [B8, E(10, 9)])]), 1),
    ("no block: jump",
     frames([((10, 7), [E(10, 11), E(10, 13)]), ((10, 7), [E(10, 11), E(10, 13)]), ((10, 7), [E(10, 10), E(10, 12)]), ((10, 7), [E(10, 9), E(10, 11)])]), 1),
    ("block right above Mario as well: jump",
     frames([((10, 7), [B9, block(7, 8), E(10, 11), E(10, 13)]), ((10, 7), [B9, block(7, 8), E(10, 11), E(10, 13)]), ((10, 7), [B8, block(7, 7), E(10, 10), E(10, 12)]), ((10, 7), [B8, block(7, 7), E(10, 9), E(10, 11)])]), 1),
    ("landed one decision ago: jump",
     frames([((8, 7), [B9, E(10, 11), E(10, 13)]), ((9, 7), [B9, E(10, 11), E(10, 13)]), ((10, 7), [B8, E(10, 10), E(10, 12)]), ((10, 7), [B8, E(10, 9), E(10, 11)])]), 1),
    ("pair at 2,4 and an enemy 1 ahead: jump",
     frames([((10, 7), [B9, E(10, 11), E(10, 13)]), ((10, 7), [B9, E(10, 11), E(10, 13)]), ((10, 7), [B8, E(10, 10), E(10, 12)]), ((10, 7), [B8, E(10, 8), E(10, 9), E(10, 11)])]), 1),
    ("col 8 version: wait",
     frames([((10, 8), [block(7, 10), E(10, 12), E(10, 14)]), ((10, 8), [block(7, 10), E(10, 12), E(10, 14)]), ((10, 8), [B9, E(10, 11), E(10, 13)]), ((10, 8), [B9, E(10, 10), E(10, 12)])]), 0),
]
sys.exit(1 if check(w, cases, names) else 0)
