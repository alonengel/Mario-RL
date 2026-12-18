"""Check the step-2 design on hand-drawn maps. Usage: check2.py FILE.npz [-v]"""
import sys

import numpy as np

from check import act, scene  # same folder

EMP, SOL, ENE, MAR = 0, 1, 2, 3


def main(path):
    with np.load(path) as z:
        w = {k: z[k] for k in z.files}
    bad = 0

    def expect(name, maps, want):
        nonlocal bad
        a, q = act(w, maps)
        ok = a == want
        bad += not ok
        if not ok or "-v" in sys.argv:
            print(("ok  " if ok else "BAD ") + f"{name}: action {a}, wanted {want}   q3={q[3]:.1f} q4={q[4]:.1f} q6={q[6]:.1f}")

    for c in range(1, 9):
        expect(f"flat c={c}", scene((10, c)), 3)
        for d in (1, 2, 3):
            expect(f"enemy +{d} c={c}", scene((10, c), enemies=[(10, c + d)]), 4)
        expect(f"enemy +4 c={c}", scene((10, c), enemies=[(10, c + 4)]), 3)
        expect(f"wall +2 c={c}", scene((10, c), solids=[(10, c + 2), (9, c + 2)]), 4)
        expect(f"wall +3 c={c}", scene((10, c), solids=[(10, c + 3), (9, c + 3)]), 3)
        expect(f"block overhead c={c}", scene((10, c), solids=[(7, c + 1), (7, c + 2)]), 3)
        # pits
        expect(f"pit3 +1 c={c}", scene((10, c), pits=[c + 1, c + 2, c + 3]), 4)
        expect(f"pit3 +2 c={c}", scene((10, c), pits=[c + 2, c + 3, c + 4]), 3)
        expect(f"pit2 +2 c={c}", scene((10, c), pits=[c + 2, c + 3]), 4)
        expect(f"pit2 +3 c={c}", scene((10, c), pits=[c + 3, c + 4]), 3)
        expect(f"over pit same row c={c}", scene((10, c), pits=[c, c + 1]), 4)
        expect(f"rising, pit +2 c={c}", scene([(10, c)] * 3 + [(9, c)], pits=[c + 2, c + 3, c + 4]), 4)
        expect(f"rising over pit c={c}", scene([(10, c), (10, c), (9, c), (8, c)], pits=[c - 1, c, c + 1]), 4)
        expect(f"rising, pit behind c={c}", scene([(10, c), (9, c), (8, c), (7, c)], pits=[c - 2, c - 1]), 3)
        # hop: after take-off on flat ground, no reason to hold
        expect(f"hop release c={c}", scene([(10, c)] * 3 + [(9, c)], enemies=[(10, c + 1)]), 3)
        expect(f"hop release scroll c={c}", scene([(10, c + 1)] * 3 + [(9, c)], enemies=[(10, c + 2)]), 3)
        expect(f"apex no reason c={c}", scene([(9, c), (8, c), (7, c), (7, c)]), 3)
        expect(f"falling c={c}", scene([(7, c), (7, c), (8, c), (9, c)]), 3)
        # enemy in the hop's landing zone -> hold
        for d in (5, 6, 7):
            if c + d < 16:
                expect(f"rise, enemy +{d} below c={c}", scene([(10, c)] * 3 + [(9, c)], enemies=[(10, c + 1), (10, c + d)]), 4)
                expect(f"rise2, enemy +{d} below c={c}", scene([(10, c), (10, c), (9, c), (8, c)], enemies=[(10, c + d)]), 4)
        expect(f"rise, enemy +4 below c={c}", scene([(10, c)] * 3 + [(9, c)], enemies=[(10, c + 1), (10, c + 4)]), 3)
        # walls: keep holding while the pipe is beside or one row below-ahead
        pipe = [(r, cc) for r in range(7, 11) for cc in (c + 1, c + 2)]
        expect(f"beside pipe rising c={c}", scene([(10, c), (10, c), (10, c), (9, c)], solids=pipe), 4)
        expect(f"beside pipe same row c={c}", scene([(10, c), (9, c), (8, c), (8, c)], solids=pipe), 4)
        expect(f"just above pipe top row c={c}", scene([(8, c), (7, c), (7, c), (6, c)], solids=pipe), 4)
        expect(f"just above pipe same row c={c}", scene([(7, c), (7, c), (6, c), (6, c)], solids=pipe), 4)
        expect(f"2 rows above pipe c={c}", scene([(7, c), (7, c), (6, c), (5, c)], solids=pipe), 3)
        expect(f"landing by wall c={c}", scene([(8, c), (8, c), (9, c), (10, c)], solids=pipe), 3)
        expect(f"stand by wall 2 maps c={c}", scene([(8, c), (9, c), (10, c), (10, c)], solids=pipe), 4)
        expect(f"blocked 4 maps c={c}", scene((10, c), solids=[(r, c + 1) for r in range(7, 11)]), 6)
        top2 = [(r, cc) for r in range(7, 11) for cc in (c - 1, c)]
        for d, want in ((1, 3), (2, 6), (3, 6), (4, 6), (5, 6), (6, 3)):
            if c + d < 16:
                expect(f"pipe edge, enemy below +{d} c={c}", scene((6, c), solids=top2, enemies=[(10, c + d)]), want)
        expect(f"pipe left col, enemy below +3 c={c}", scene((6, c - 1), solids=top2, enemies=[(10, c + 2)]), 3)
        expect(f"ground pit edge, enemy beyond c={c}", scene((10, c), pits=[c + 1, c + 2], enemies=[(10, c + 4)]), 4)
        expect(f"on pipe top c={c}", scene((6, c), solids=[(r, cc) for r in range(7, 11) for cc in (c - 1, c)]), 3)
        expect(f"walk off pipe c={c}", scene((6, c), solids=[(r, cc) for r in range(7, 11) for cc in (c - 2, c - 1)]), 3)
        # landing next to an enemy: press at once
        expect(f"land, enemy +1 c={c}", scene([(8, c), (8, c), (9, c), (10, c)], enemies=[(10, c + 1)]), 4)
        expect(f"land, enemy +2 c={c}", scene([(7, c), (7, c), (8, c), (10, c)], enemies=[(10, c + 2)]), 4)
        expect(f"land, enemy +3 c={c}", scene([(8, c), (8, c), (9, c), (10, c)], enemies=[(10, c + 3)]), 3)
        expect(f"falling, not landed, enemy c={c}", scene([(7, c), (7, c), (8, c), (9, c)], enemies=[(10, c + 1)]), 3)
        # stairs: top of a 4-high stair, 2-wide pit after one more top column
        st = [(r, cc) for cc, h in ((c - 3, 1), (c - 2, 2), (c - 1, 3), (c, 4), (c + 1, 4), (c + 4, 4), (c + 5, 3), (c + 6, 2))
              for r in range(11 - h, 11) if 0 <= cc < 16]
        expect(f"stair top left col c={c}", scene((6, c), solids=st, pits=[c + 2, c + 3]), 4)
        expect(f"above stair top, apex c={c}", scene([(6, c - 1), (5, c - 1), (5, c - 1), (5, c - 1)], solids=st, pits=[c + 2, c + 3]), 3)
        # one step below the top: rise 1 holds (wall), rise 2 releases
        expect(f"stair rise1 c={c}", scene([(7, c - 1)] * 3 + [(6, c - 1)], solids=st, pits=[c + 2, c + 3]), 4)
        expect(f"stair rise2 c={c}", scene([(7, c - 1), (7, c - 1), (6, c - 1), (5, c - 1)], solids=st, pits=[c + 2, c + 3]), 3)
    g = scene((10, 7))
    g[:, 9, 7] = MAR
    expect("big flat", g, 3)
    g2 = g.copy()
    g2[:, 10, 9] = ENE
    expect("big enemy +2", g2, 4)
    expect("no mario", scene((None, 0)), 3)
    print("all good" if not bad else f"{bad} BAD")


if __name__ == "__main__":
    main(sys.argv[1])
