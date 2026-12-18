"""Hand-made maps for the network of build2.py."""
import sys

import numpy as np

from scenes import block, both, check, enemy, ground, load, pipe, pit, scene, stairs

def frames(spec):
    out = []
    for (r, c), e in spec:
        g = ground()
        e(g)
        g[r, c] = 3
        out.append(g)
    return np.stack(out)


w, names = load(sys.argv[1] if len(sys.argv) > 1 else "work/try2.npz")

# stairs: steps at columns 8,9,10 (heights 1,2,3), top (4 high) at 11-12
ST = stairs(8, 4, top=2)
cases = [
    # --- everything of step 1 that must stay ---
    ("flat ground, standing", scene([10] * 4), 0),
    ("pipe 2 ahead", scene([10] * 4, edit=pipe(9, 2)), 1),
    ("pipe 1 ahead (2 high)", scene([10] * 4, edit=pipe(8, 2)), 1),
    ("pipe 1 ahead (4 high)", scene([10] * 4, edit=pipe(8, 4)), 1),
    ("pipe 3 ahead", scene([10] * 4, edit=pipe(10, 2)), 0),
    ("enemy 2 ahead", scene([10] * 4, edit=enemy(10, 9)), 1),
    ("enemy 1 ahead", scene([10] * 4, edit=enemy(10, 8)), 1),
    ("enemy 3 ahead", scene([10] * 4, edit=enemy(10, 10)), 0),
    ("pit 1 ahead", scene([10] * 4, edit=pit(8, 9)), 1),
    ("pit 2 ahead", scene([10] * 4, edit=pit(9, 10)), 0),
    ("rose in last decision", scene([10, 10, 10, 9]), 1),
    ("rose 3 decisions ago", scene([9, 8, 8, 8]), 1),
    ("hovering in the air", scene([8, 8, 8, 8]), 0),
    ("falling", scene([7, 7, 8, 9]), 0),
    ("just landed, enemy ahead", scene([8, 8, 9, 10], edit=enemy(10, 9)), 0),
    ("landed one decision ago, enemy ahead", scene([8, 9, 10, 10], edit=enemy(10, 9)), 1),
    ("big, standing", scene([10] * 4, big=True), 0),
    ("big, enemy ahead", scene([10] * 4, big=True, edit=enemy(10, 9)), 1),
    ("big, rising", scene([10, 10, 9, 8], big=True), 1),
    ("on pipe top, last column (drop 2)", scene([8] * 4, edit=pipe(6, 2)), 1),
    ("stair down, drop 1", scene([9] * 4, edit=block(10, 7)), 0),
    ("rising under a block (head bump)", scene([10, 10, 9, 8], edit=block(7, 7)), 0),
    ("rising beside a 4-high pipe", scene([10, 10, 9, 8], col=7, edit=pipe(8, 4)), 1),
    ("rising beside a 2-high pipe, 1st decision", scene([10, 10, 10, 9], col=7, edit=pipe(8, 2)), 1),
    # --- stairs ---
    ("ground, stairs 2 ahead (full jump)", scene([10] * 4, col=6, edit=ST), 1),
    ("ground, next to step 1, just arrived", scene([10] * 4, cols=[5, 6, 6, 7], edit=ST), 0),
    ("ground, next to step 1, standing still", scene([10] * 4, col=7, edit=ST), 1),
    ("hop from ground at step 1: 1st decision -> release", scene([10, 10, 10, 9], col=7, edit=ST), 0),
    ("on step 1, landed 1 decision ago", scene([8, 8, 9, 9], col=8, edit=ST), 0),
    ("on step 1, landed 2 decisions ago", scene([8, 9, 9, 9], col=8, edit=ST), 1),
    ("on step 1, standing still", scene([9] * 4, col=8, edit=ST), 1),
    ("hop from step 1: 1st decision -> release", scene([9, 9, 9, 8], col=8, edit=ST), 0),
    ("on step 3, standing still (top ahead)", scene([7] * 4, col=10, edit=ST), 1),
    ("hop from step 3: 1st decision -> release", scene([7, 7, 7, 6], col=10, edit=ST), 0),
    ("hop from step 3: 2nd decision (no effect)", scene([7, 7, 6, 5], col=10, edit=ST), 1),
    ("on the top, first column", scene([6] * 4, col=11, edit=both(ST, pit(13, 14))), 0),
    ("on the top, last column, pit ahead", scene([6] * 4, col=12, edit=both(ST, pit(13, 14))), 1),
    ("just landed on the top, last column", scene([5, 5, 5, 6], col=12, edit=both(ST, pit(13, 14))), 0),
    ("running jump to stairs, 1st decision, column changed", scene([10, 10, 10, 9], cols=[6, 6, 6, 7], edit=ST), 1),
    ("running jump to stairs, 1st decision, screen scrolled", frames([((10, 6), ST), ((10, 6), ST), ((10, 6), ST), ((9, 6), stairs(7, 4, top=2))]), 1),
    ("standing jump at a 4-high wall, 1st decision", scene([10, 10, 10, 9], col=7, edit=pipe(8, 4)), 1),
    # --- pits and forced jumps ---
    ("jump 1st decision, pit starts 5 ahead -> release", scene([10, 10, 10, 9], edit=pit(12, 14)), 0),
    ("jump 1st decision, pit starts 4 ahead -> release", scene([10, 10, 10, 9], edit=pit(11, 12)), 0),
    ("jump 1st decision, pit starts 6 ahead -> release", scene([10, 10, 10, 9], edit=pit(13, 14)), 0),
    ("jump 2nd decision, pit starts 5 ahead -> release", scene([10, 10, 9, 8], edit=pit(12, 14)), 0),
    ("jump 1st decision, pit starts 3 ahead -> hold", scene([10, 10, 10, 9], edit=pit(10, 11)), 1),
    ("jump 1st decision, pit starts 7 ahead -> hold", scene([10, 10, 10, 9], edit=pit(14, 15)), 1),
    ("jump 1st decision, pit 2nd column 4 ahead -> hold", scene([10, 10, 10, 9], edit=pit(10, 12)), 1),
    ("pit jump from the edge, 1st decision -> hold", scene([10, 10, 10, 9], edit=pit(8, 10)), 1),
    ("pit jump, 2nd decision above the pit -> hold", scene([10, 10, 9, 8], col=8, edit=pit(8, 10)), 1),
    ("jump 3rd decision (row 7), pit 5 ahead -> hold", scene([10, 9, 8, 7], edit=pit(12, 14)), 1),
    ("standing on ground, pit starts 5 ahead", scene([10] * 4, edit=pit(12, 14)), 0),
    ("standing on a 1-high step, wall ahead, pit 5 ahead", scene([9] * 4, col=8, edit=both(stairs(8, 4, top=2), pit(13, 14))), 1),
    ("col 8: jump 1st decision, pit starts 5 ahead", scene([10, 10, 10, 9], col=8, edit=pit(13, 14)), 0),
    ("col 9: jump 1st decision, pit starts 4 ahead", scene([10, 10, 10, 9], col=9, edit=pit(13, 14)), 0),
    ("col 4: jump 1st decision, pit starts 6 ahead", scene([10, 10, 10, 9], col=4, edit=pit(10, 11)), 0),
    ("no mario", np.stack([ground()] * 4), 0),
]
sys.exit(1 if check(w, cases, names) else 0)
