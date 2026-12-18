"""Design 1: the first hand-written network.  Run from the packet folder:  python work/design1.py
Writes work/try1.npz.  The rules are documented in work/why1.md.
"""
import sys

import numpy as np

sys.path.insert(0, "work")
from netlib import ENEMY, MARIO, SOLID, T0, T1, T2, T3, Net

MR = range(0, 11)    # Mario rows handled (row 10 = standing on the ground)
MC = range(2, 13)    # Mario columns handled (seen: 3..8)


def build():
    n = Net()
    row3 = lambda frame, cls, dr, wt: [(frame, cls, dr, dc, wt) for dc in (-1, 0, 1)]

    # ---------------- conv 1: local detectors ----------------
    n.conv1("S", [(T0, SOLID, 0, 0, 1)])                      # solid here, now
    n.conv1("E", [(T0, ENEMY, 0, 0, 1)])                      # enemy here, now
    # GJ "may start a jump": Mario here, solid directly below, he was in this same row one decision ago
    #    (so he is really standing, not passing by), and he was NOT one row lower 2 or 3 decisions ago
    #    (if he was, he just jumped up here and A may still be down: give one decision of release).
    n.conv1("GJ", [(T0, MARIO, 0, 0, 1), (T0, SOLID, 1, 0, 1)] + row3(T1, MARIO, 0, 1)
            + row3(T2, MARIO, 1, -1) + row3(T3, MARIO, 1, -1), bias=-2)
    # AH "airborne and rose a row in the last two decisions" = AHa + AHb (never both)
    n.conv1("AHa", [(T0, MARIO, 0, 0, 1), (T0, MARIO, 1, 0, -1), (T0, SOLID, 1, 0, -1)] + row3(T1, MARIO, 1, 1), bias=-1)
    n.conv1("AHb", [(T0, MARIO, 0, 0, 1), (T0, MARIO, 1, 0, -1), (T0, SOLID, 1, 0, -1)] + row3(T2, MARIO, 1, 1)
            + row3(T1, MARIO, 1, -1), bias=-1)
    # PIT (read in row 12 only): this cell and the one above are not solid = the ground is missing in this column
    n.conv1("PIT", [(T0, SOLID, 0, 0, -1), (T0, SOLID, -1, 0, -1)], bias=1)
    # L (read one row below Mario): solid to the right of this cell, and no solid below this cell
    #    = "the top of a wall is just under my height and the floor is far below" (pipe yes, stair step no)
    n.conv1("L", [(T0, SOLID, 0, 1, 1), (T0, SOLID, 1, 0, -1)])

    # ---------------- conv 3: carry the maps at full resolution ----------------
    n.carry("S", [("S", 1)])
    n.carry("E", [("E", 1)])
    n.carry("GJ", [("GJ", 1)])
    n.carry("AH", [("AHa", 1), ("AHb", 1)])
    n.carry("PIT", [("PIT", 1)])
    n.carry("L", [("L", 1)])

    # ---------------- Linear 6: rule units, one pair per Mario cell ----------------
    for r in MR:
        for c in MC:
            # PRESS (start a jump) when standing and: wall in the next cell, enemy 1-2 cells ahead in my row,
            # or no ground in the next column.
            n.rule("press", "GJ", r, c, [
                ("S", r, c + 1, 1),
                ("E", r, c + 1, 1), ("E", r, c + 2, 1),
                ("PIT", 12, c + 1, 1),
            ])
            # HOLD (keep A down while rising) when: the wall is still at my height; or its top is just below me and
            # the floor is far (high wall: go for full height); or an enemy is below/ahead; or I am over / next to a pit.
            terms = [("S", r, c + 1, 1), ("L", r + 1, c, 1), ("PIT", 12, c, 1), ("PIT", 12, c + 1, 1)]
            terms += [("E", r + dr, c + dc, 1) for dr in range(0, 5) for dc in range(0, 4)]
            n.rule("hold", "AH", r, c, terms)
    return n


if __name__ == "__main__":
    n = build()
    n.save("work/try1.npz")
    w = n.w
    print("conv1 channels", len(n.conv1_names), "maps", len(n.maps), "units", len(n.units))
    print({k: int((v != 0).sum()) for k, v in w.items()})
