"""Check the step-8 candidate (build9.py) on hand-drawn maps. Usage: check4.py FILE.npz [-v]"""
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
            print(("ok  " if ok else "BAD ") + f"{name}: action {a}, wanted {want}   q0={q[0]:.0f} q3={q[3]:.0f} q4={q[4]:.0f} q6={q[6]:.0f}")

    for c in range(3, 9):
        expect(f"flat c={c}", scene((10, c)), 3)
        for d in (1, 2, 3):
            expect(f"enemy +{d} c={c}", scene((10, c), enemies=[(10, c + d)]), 4)
        expect(f"enemy +4 c={c}", scene((10, c), enemies=[(10, c + 4)]), 3)
        expect(f"wall +2 c={c}", scene((10, c), solids=[(10, c + 2), (9, c + 2)]), 4)
        expect(f"wall +3 c={c}", scene((10, c), solids=[(10, c + 3), (9, c + 3)]), 3)
        expect(f"block overhead c={c}", scene((10, c), solids=[(7, c + 1), (7, c + 2)]), 3)
        # pits
        expect(f"pit3 +1 c={c}", scene((10, c), pits=[c + 1, c + 2, c + 3]), 4)
        expect(f"pit3 +2 c={c}", scene((10, c), pits=[c + 2, c + 3, c + 4]), 4)
        expect(f"pit3 +3 c={c}", scene((10, c), pits=[c + 3, c + 4, c + 5]), 3)
        expect(f"pit2 +2 c={c}", scene((10, c), pits=[c + 2, c + 3]), 4)
        expect(f"pit2 +3 c={c}", scene((10, c), pits=[c + 3, c + 4]), 3)
        expect(f"over pit, same row, no ground c={c}", scene((10, c), pits=[c, c + 1]), 3)
        expect(f"rising 1, pit +2 c={c}", scene([(10, c)] * 3 + [(9, c)], pits=[c + 2, c + 3, c + 4]), 4)
        expect(f"rising 2, pit +2 c={c}", scene([(10, c), (10, c), (9, c), (8, c)], pits=[c + 2, c + 3, c + 4]), 4)
        expect(f"rising 3, pit +2 c={c}", scene([(10, c), (9, c), (8, c), (7, c)], pits=[c + 2, c + 3, c + 4]), 4)
        expect(f"rising 2, pit +4 c={c}", scene([(10, c), (10, c), (9, c), (8, c)], pits=[c + 4, c + 5, c + 6]), 4)
        expect(f"rising 3, pit +1 c={c}", scene([(10, c), (9, c), (8, c), (7, c)], pits=[c + 1, c + 2, c + 3]), 4)
        expect(f"rising over pit c={c}", scene([(10, c), (10, c), (9, c), (8, c)], pits=[c - 1, c, c + 1]), 4)
        expect(f"rising, pit behind c={c}", scene([(10, c), (9, c), (8, c), (7, c)], pits=[c - 2, c - 1]), 3)
        expect(f"land at pit edge c={c}", scene([(8, c), (8, c), (9, c), (10, c)], pits=[c + 1, c + 2, c + 3]), 4)
        expect(f"land, pit +2 c={c}", scene([(8, c), (8, c), (9, c), (10, c)], pits=[c + 2, c + 3, c + 4]), 3)
        # hop: first decision after take-off from the ground holds, the second needs a reason
        expect(f"first rise holds c={c}", scene([(10, c)] * 3 + [(9, c)], enemies=[(10, c + 1)]), 4)
        expect(f"first rise holds, scroll c={c}", scene([(10, c + 1)] * 3 + [(9, c)], enemies=[(10, c + 2)]), 4)
        expect(f"second rise releases c={c}", scene([(10, c), (10, c), (9, c), (8, c)], enemies=[(10, c + 1)]), 3)
        expect(f"second rise, enemy +4 c={c}", scene([(10, c), (10, c), (9, c), (8, c)], enemies=[(10, c + 4)]), 3)
        expect(f"apex no reason c={c}", scene([(9, c), (8, c), (7, c), (7, c)]), 3)
        expect(f"falling c={c}", scene([(7, c), (7, c), (8, c), (9, c)]), 3)
        for d in (5, 6, 7):
            if c + d < 16:
                expect(f"rise2, enemy +{d} below c={c}", scene([(10, c), (10, c), (9, c), (8, c)], enemies=[(10, c + d)]), 4)
                expect(f"apex, enemy +{d} below c={c}", scene([(8, c), (7, c), (6, c), (6, c)], enemies=[(10, c + d)]), 4)
        # low floating block: the first rise must not hold; a pipe (solid in rows 7 and 8) is no such block
        for d in (0, 1, 2, 3):
            expect(f"first rise under block +{d}, enemy near c={c}", scene([(10, c)] * 3 + [(9, c)], solids=[(7, c + d)], enemies=[(10, c + 1), (10, c + 5)]), 3)
        expect(f"first rise, block +2, enemies +3,+4: climb c={c}", scene([(10, c)] * 3 + [(9, c)], solids=[(7, c + 2), (7, c - 1)], enemies=[(10, c + 3), (10, c + 4)]), 4)
        expect(f"first rise, block +2, enemy +2: no climb c={c}", scene([(10, c)] * 3 + [(9, c)], solids=[(7, c + 2), (7, c + 3)], enemies=[(10, c + 2)]), 3)
        expect(f"first rise, block +3 only, enemy +3 c={c}", scene([(10, c)] * 3 + [(9, c)], solids=[(7, c + 3)], enemies=[(10, c + 3)]), 3)
        expect(f"first rise, blocks +1,+2 c={c}", scene([(10, c)] * 3 + [(9, c)], solids=[(7, c + 1), (7, c + 2)], enemies=[(10, c + 3)]), 3)
        expect(f"first rise, blocks +2,+3, enemy +4: climb c={c}", scene([(10, c)] * 3 + [(9, c)], solids=[(7, c + 2), (7, c + 3)], enemies=[(10, c + 4)]), 4)
        expect(f"first rise, 4-high pipe +2 c={c}", scene([(10, c)] * 3 + [(9, c)], solids=[(r, c + 2) for r in range(7, 11)]), 4)
        expect(f"first rise, blocks +0,+2 c={c}", scene([(10, c)] * 3 + [(9, c)], solids=[(7, c), (7, c + 2)], enemies=[(10, c + 3)]), 3)
        expect(f"second rise, block diagonally ahead c={c}", scene([(10, c), (10, c), (9, c), (8, c)], solids=[(7, c + 1)], enemies=[(10, c + 2)]), 4)
        expect(f"third rise beside the block c={c}", scene([(10, c), (9, c), (8, c), (7, c)], solids=[(7, c + 1)], enemies=[(10, c + 2)]), 4)
        expect(f"fourth rise, block below-ahead c={c}", scene([(9, c), (8, c), (7, c), (6, c)], solids=[(7, c + 1)], enemies=[(10, c + 2)]), 4)
        expect(f"fifth rise above the block c={c}", scene([(8, c), (7, c), (6, c), (5, c)], solids=[(7, c + 1)], enemies=[(10, c + 2)]), 3)
        expect(f"on a floating block, enemy in drop zone c={c}", scene((6, c), solids=[(7, c)], enemies=[(10, c + 3)]), 3)
        expect(f"on a brick row, one before the end, enemy below c={c}", scene((6, c - 1), solids=[(7, c - 2), (7, c - 1), (7, c)], enemies=[(10, c + 3)]), 3)
        expect(f"first rise, block +4 c={c}", scene([(10, c)] * 3 + [(9, c)], solids=[(7, c + 4)], enemies=[(10, c + 1)]), 4)
        expect(f"second rise under block c={c}", scene([(10, c), (10, c), (9, c), (8, c)], solids=[(7, c)], enemies=[(10, c + 1)]), 3)
        expect(f"bounce at row 9, enemy +5 c={c}", scene([(10, c), (9, c), (9, c), (9, c)], enemies=[(10, c + 5)]), 3)
        # walls
        pipe = [(r, cc) for r in range(7, 11) for cc in (c + 1, c + 2)]
        expect(f"beside pipe rising c={c}", scene([(10, c), (10, c), (10, c), (9, c)], solids=pipe), 4)
        expect(f"beside pipe same row c={c}", scene([(10, c), (9, c), (8, c), (8, c)], solids=pipe), 4)
        expect(f"just above pipe top row c={c}", scene([(8, c), (7, c), (7, c), (6, c)], solids=pipe), 4)
        expect(f"just above pipe same row c={c}", scene([(7, c), (7, c), (6, c), (6, c)], solids=pipe), 4)
        expect(f"2 rows above pipe c={c}", scene([(7, c), (7, c), (6, c), (5, c)], solids=pipe), 3)
        far = [(r, cc) for r in range(7, 11) for cc in (c + 3, c + 4)]
        expect(f"second rise, pipe +3 c={c}", scene([(10, c), (10, c), (9, c), (8, c)], solids=far), 4)
        expect(f"landing by wall c={c}", scene([(8, c), (8, c), (9, c), (10, c)], solids=pipe), 3)
        expect(f"stand by wall 2 maps c={c}", scene([(8, c), (9, c), (10, c), (10, c)], solids=pipe), 4)
        expect(f"blocked 4 maps c={c}", scene((10, c), solids=[(r, c + 1) for r in range(7, 11)]), 6)
        # ledges and waiting
        top2 = [(r, cc) for r in range(7, 11) for cc in (c - 1, c)]
        for d, want in ((1, 3), (2, 6), (3, 6), (4, 6), (5, 6), (6, 3)):
            if c + d < 16:
                expect(f"pipe edge, enemy below +{d} c={c}", scene((6, c), solids=top2, enemies=[(10, c + d)]), want)
        expect(f"pipe left col, enemy in drop zone c={c}", scene((6, c - 1), solids=top2, enemies=[(10, c + 2)]), 0)
        expect(f"pipe left col, enemy by the pipe c={c}", scene((6, c - 1), solids=top2, enemies=[(10, c + 1)]), 3)
        expect(f"pipe left col, no enemy c={c}", scene((6, c - 1), solids=top2), 3)
        if 6 <= c <= 10:   # the air rules exist for Mario's columns 5-10
            # air return: a jump from the pipe top (stood there 3 decisions ago) with enemies ahead
            expect(f"jump from pipe left col c={c}", scene([(6, c - 1), (6, c - 1), (6, c - 1), (5, c - 1)], solids=top2, enemies=[(10, c + 3)]), 0)
            expect(f"jump from pipe left col, 2nd c={c}", scene([(6, c - 1), (6, c - 1), (5, c - 1), (4, c - 1)], solids=top2, enemies=[(10, c + 3)]), 0)
            expect(f"jump from pipe left col, 3rd: high and not rising c={c}", scene([(6, c - 1), (5, c - 1), (4, c - 1), (4, c - 1)], solids=top2, enemies=[(10, c + 3)]), 0)
            expect(f"small hop from pipe, 3rd, only 2 rows above (no memory left) c={c}", scene([(6, c - 1), (5, c - 1), (5, c - 1), (5, c - 1)], solids=top2, enemies=[(10, c + 3)]), 3)
            expect(f"flew over the pipe top in one map c={c}", scene([(6, c - 1), (5, c - 1), (5, c), (5, c + 1)], solids=top2, enemies=[(10, c + 4)]), 3)
            expect(f"jump from pipe, now over the last col c={c}", scene([(6, c - 1), (6, c - 1), (5, c - 1), (4, c)], solids=top2, enemies=[(10, c + 3)]), 6)
            expect(f"jump from pipe last col c={c}", scene([(6, c), (6, c), (6, c), (5, c)], solids=top2, enemies=[(10, c + 6)]), 6)
            expect(f"jump from pipe last col, now past it c={c}", scene([(6, c), (6, c), (5, c), (4, c + 1)], solids=top2, enemies=[(10, c + 6)]), 6)
            expect(f"jump from pipe, no enemy c={c}", scene([(6, c), (6, c), (6, c), (5, c)], solids=top2), 3)
            expect(f"4th decision of that jump (no memory left) c={c}", scene([(5, c - 1), (4, c - 1), (4, c - 1), (5, c - 1)], solids=top2), 3)
            expect(f"fly over a pipe from the ground c={c}", scene([(8, c - 2), (7, c - 2), (6, c - 1), (5, c - 1)], solids=top2, enemies=[(10, c + 3)]), 3)
            expect(f"fly over a pipe, high c={c}", scene([(6, c - 2), (5, c - 1), (5, c - 1), (5, c)], solids=top2, enemies=[(10, c + 3)]), 3)
        if 6 <= c <= 10:
            # high above the pipe, not rising, no memory of standing: stay above it
            expect(f"high above pipe left col, same row c={c}", scene((4, c - 1), solids=top2, enemies=[(10, c + 3)]), 0)
            expect(f"high above pipe last col, same row c={c}", scene((4, c), solids=top2, enemies=[(10, c + 3)]), 6)
            expect(f"high above pipe last col, falling c={c}", scene([(3, c), (3, c), (3, c), (4, c)], solids=top2, enemies=[(10, c + 3)]), 6)
            expect(f"high above pipe, rising c={c}", scene([(6, c), (5, c), (5, c), (4, c)], solids=top2, enemies=[(10, c + 3)]), 3)
            expect(f"high above pipe, no enemy c={c}", scene((4, c), solids=top2), 3)
            expect(f"2 rows above the pipe top, same row (normal flight) c={c}", scene([(6, c - 2), (5, c - 1), (5, c - 1), (5, c)], solids=top2, enemies=[(10, c + 3)]), 3)
        if c + 7 < 16:
            expect(f"rising 2, 2-wide pit +5 c={c}", scene([(10, c), (10, c), (9, c), (8, c)], pits=[c + 5, c + 6]), 4)
            expect(f"rising 2, 3-wide pit +5 c={c}", scene([(10, c), (10, c), (9, c), (8, c)], pits=[c + 5, c + 6, c + 7]), 3)
            expect(f"rising 2, 2-wide pit +6 c={c}", scene([(10, c), (10, c), (9, c), (8, c)], pits=[c + 6, c + 7]), 3)
        expect(f"ground pit edge, enemy beyond c={c}", scene((10, c), pits=[c + 1, c + 2], enemies=[(10, c + 4)]), 4)
        expect(f"on pipe top c={c}", scene((6, c), solids=top2), 3)
        expect(f"walk off pipe c={c}", scene((6, c), solids=[(r, cc) for r in range(7, 11) for cc in (c - 2, c - 1)]), 3)
        # landing next to an enemy
        expect(f"land, enemy +1 c={c}", scene([(8, c), (8, c), (9, c), (10, c)], enemies=[(10, c + 1)]), 4)
        expect(f"land 2 rows, enemy +2 c={c}", scene([(7, c), (7, c), (8, c), (10, c)], enemies=[(10, c + 2)]), 4)
        expect(f"land, enemy +3 c={c}", scene([(8, c), (8, c), (9, c), (10, c)], enemies=[(10, c + 3)]), 3)
        expect(f"falling, not landed, enemy c={c}", scene([(7, c), (7, c), (8, c), (9, c)], enemies=[(10, c + 1)]), 3)
        # stairs: 4-high top at columns c, c+1, then a 2-wide pit, then stairs down
        st = [(r, cc) for cc, h in ((c - 3, 1), (c - 2, 2), (c - 1, 3), (c, 4), (c + 1, 4), (c + 4, 4), (c + 5, 3), (c + 6, 2))
              for r in range(11 - h, 11) if 0 <= cc < 16]
        pp = [c + 2, c + 3]
        expect(f"stair top left col c={c}", scene((6, c), solids=st, pits=pp), 3)
        expect(f"stair top right col c={c}", scene((6, c + 1), solids=st, pits=pp), 4)
        expect(f"land on stair top right col c={c}", scene([(4, c + 1), (4, c + 1), (5, c + 1), (6, c + 1)], solids=st, pits=pp), 4)
        expect(f"land on stair top left col c={c}", scene([(4, c), (4, c), (5, c), (6, c)], solids=st, pits=pp), 3)
        expect(f"hover above stair top right col c={c}", scene((5, c + 1), solids=st, pits=pp), 3)
        expect(f"hover above stair top left col c={c}", scene((5, c), solids=st, pits=pp), 3)
        expect(f"rise from top right col c={c}", scene([(6, c + 1)] * 3 + [(5, c + 1)], solids=st, pits=pp), 4)
        expect(f"same row high over pit c={c}", scene([(5, c + 2), (4, c + 2), (3, c + 2), (3, c + 2)], solids=st, pits=pp), 4)
        if 5 <= c - 1 <= 11 and c + 2 < 16:
            # flight over the stairs, rising at row 6 one column before the top, rows 9, 8, 7, 6
            fl = [(9, c - 1), (8, c - 1), (7, c - 1), (6, c - 1)]
            expect(f"late stair flight (pit +3): release c={c}", scene(fl, solids=st, pits=pp), 3)
            fl2 = [(9, c - 2), (8, c - 2), (7, c - 2), (6, c - 2)]
            expect(f"stair flight on time (pit +4): hold c={c}", scene(fl2, solids=st, pits=pp), 4)
            expect(f"jump from the step below the top (pit +3): hold c={c}", scene([(7, c - 1)] * 3 + [(6, c - 1)], solids=st, pits=pp), 4)
        expect(f"flat ground, rising at row 6, pit +3: hold c={c}", scene([(9, c), (8, c), (7, c), (6, c)], pits=[c + 3, c + 4, c + 5]), 4)
        expect(f"stair rise1 c={c}", scene([(7, c - 1)] * 3 + [(6, c - 1)], solids=st, pits=pp), 4)
        expect(f"stair rise2 c={c}", scene([(7, c - 1), (7, c - 1), (6, c - 1), (5, c - 1)], solids=st, pits=pp), 3)
        expect(f"rising high over stairs, pit +4 c={c}", scene([(8, c - 2), (7, c - 2), (6, c - 2), (5, c - 2)], solids=st, pits=pp), 3)
        expect(f"rising high over stairs, pit +3 c={c}", scene([(7, c - 1), (6, c - 1), (5, c - 1), (4, c - 1)], solids=st, pits=pp), 3)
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
