"""Hand-made maps for the additions of build6.py (landings)."""
import sys

import numpy as np

from scenes import block, both, check, enemy, ground, load, pipe, pit, scene, stairs

w, names = load(sys.argv[1] if len(sys.argv) > 1 else "work/try6.npz")
E = enemy
cases = [
    ("landing rows 7,8,9,10, enemy 2 ahead: jump at once", scene([7, 8, 9, 10], edit=E(10, 9)), 1),
    ("landing rows 6,7,9,10, enemy 2 ahead: jump at once", scene([6, 7, 9, 10], edit=E(10, 9)), 1),
    ("landing rows 8,8,9,10 (bumped or short jump), enemy 1 ahead: jump at once", scene([8, 8, 9, 10], edit=E(10, 8)), 1),
    ("landing rows 8,8,9,10, two enemies within 2: jump at once", scene([8, 8, 9, 10], edit=both(E(10, 8), E(10, 9))), 1),
    ("landing rows 7,8,9,10, nothing ahead: 0", scene([7, 8, 9, 10]), 0),
    ("landing rows 6,7,8,10 (2 rows in the last decision), enemy: wait", scene([6, 7, 8, 10], edit=E(10, 9)), 0),
    ("landing rows 8,9,9,10, enemy: wait", scene([8, 9, 9, 10], edit=E(10, 9)), 0),
    ("landing rows 9,8,9,10 (tiny hop), enemy: wait", scene([9, 8, 9, 10], edit=E(10, 9)), 0),
    ("landing rows 9,9,9,10 on the ground (bounce), enemy 2 ahead: jump at once", scene([9, 9, 9, 10], edit=E(10, 9)), 1),
    ("landing rows 9,9,9,10 on the ground, two enemies within 2: jump at once", scene([9, 9, 9, 10], edit=both(E(10, 8), E(10, 9))), 1),
    ("landing rows 9,9,9,10 on the ground, nothing: 0", scene([9, 9, 9, 10]), 0),
    ("landing rows 9,9,9,10, wall ahead: waits as before", scene([9, 9, 9, 10], edit=pipe(9, 2)), 0),
    ("slow step down onto a block (rows 8,8,8,9), enemy ahead on the block level: wait", scene([8, 8, 8, 9], edit=both(lambda g: g.__setitem__((10, slice(6, 12)), 1), E(9, 9))), 0),
    ("landing rows 7,8,9,10, pipe 2 ahead: waits as before", scene([7, 8, 9, 10], edit=pipe(9, 2)), 0),
    ("landing rows 7,8,9,10 in the last column before a pit: jump at once", scene([7, 8, 9, 10], edit=pit(8, 10)), 1),
    ("landing rows 8,8,9,10 in the last column before a pit: jump at once", scene([8, 8, 9, 10], edit=pit(8, 9)), 1),
    ("landing rows 9,9,9,10 in the last column before a pit: waits", scene([9, 9, 9, 10], edit=pit(8, 10)), 0),
    ("fast landing two columns before a pit: 0", scene([7, 8, 9, 10], edit=pit(9, 10)), 0),
    ("falling past row 9 in the air (no ground yet)", scene([6, 7, 8, 9], edit=E(10, 9)), 0),
    ("one decision after a fast landing with enemy, still standing: let go", scene([8, 9, 10, 10], edit=E(10, 9)), 0),
    ("two decisions after: jump", scene([9, 10, 10, 10], edit=E(10, 9)), 1),
    ("one decision after a fast landing, enemy only now within 2: jump",
     np.stack([scene([8, 9, 10, 10], edit=E(10, 10))[k] if k < 3 else scene([8, 9, 10, 10], edit=E(10, 9))[3] for k in range(4)]), 1),
    ("one decision after a fast landing at a pipe: jump (as before)", scene([8, 9, 10, 10], edit=pipe(9, 4)), 1),
    ("one decision after a slow landing (rows 9,9,10,10) with enemy: jump", scene([9, 9, 10, 10], edit=E(10, 9)), 1),
    ("one decision after a 2-row landing (rows 7,8,10,10) with enemy: jump", scene([7, 8, 10, 10], edit=E(10, 9)), 1),
    ("walking, enemy 2 ahead: jump", scene([10] * 4, edit=E(10, 9)), 1),
    ("walking, two enemies: jump", scene([10] * 4, edit=both(E(10, 8), E(10, 9))), 1),
    ("landing on a pipe top's last column, rows 5,6,7,8: waits as before", scene([5, 6, 7, 8], edit=pipe(6, 2)), 0),
    ("rising: hold", scene([10, 10, 9, 8]), 1),
    ("falling in the air: 0", scene([5, 6, 7, 8]), 0),
    ("landing rows 7,8,9,10 screen scrolled", scene([7, 8, 9, 10], cols=[7, 8, 7, 8], edit=E(10, 10)), 1),
    ("fast landing at the lone brick with a pair at 2,4 (no walking before): jump at once", scene([7, 8, 9, 10], edit=both(block(7, 8), E(10, 9), E(10, 11))), 1),
]
sys.exit(1 if check(w, cases, names) else 0)
