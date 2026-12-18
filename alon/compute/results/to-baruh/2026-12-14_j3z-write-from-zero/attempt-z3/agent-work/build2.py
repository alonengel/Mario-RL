"""Step 2 = step 1 + two repairs that the trace of step 1 asked for.

A (stairs): on a stair step the next step is a wall 1 cell high right next to Mario. Step 1 made a full jump there,
   which from the 3rd step of the second stairs comes down in the pit behind the 2-wide top (6 deaths at x 2470).
   Now: a wall exactly 1 high and adjacent -> wait until Mario stands still against it (same picture 2 decisions
   ago), then jump and release at once (a hop: 2 cells high, lands on the next step). Walls seen 2 cells ahead with a
   free cell in between, and adjacent walls 2 or more high, are jumped as before (full jump).
B (pits): a random forced jump 70-95 px before a pit lands in it (4 deaths at x 1410). A jump released after
   1 or 2 decisions lands only 42 / 49 px after the take-off. Now: Mario in the air on row 9 or 8 (= first or second
   decision of a jump from ground level) and the FIRST column of a pit is 4, 5 or 6 columns ahead -> release.

Action 1  <=>  NOT falling AND NOT cut AND (rising OR [standing AND trigger])
"""
import json
import sys

from netlib import EMP, ENE, MAR, SOL, Net

NEW = 3


def build():
    net = Net()
    # ---- as in step 1 -----------------------------------------------------------------------
    taps = [(NEW, MAR, 0, 0, 3.0), (NEW, MAR, 1, 0, -3.0), (NEW, SOL, -1, 0, -3.0)]
    taps += [(f, MAR, 1, dj, 1.0) for f in (0, 1, 2) for dj in (-1, 0, 1)]
    net.conv1("R", taps, -3.0)                                   # rose within the last 3 decisions

    taps = [(NEW, MAR, 1, 0, 2.0)]
    taps += [(2, MAR, di, dj, 1.0) for di in (-1, 0) for dj in (-1, 0, 1)]
    taps += [(2, MAR, 1, dj, -1.0) for dj in (-1, 0, 1)]
    net.conv1("F", taps, -2.0)                                   # fell during the last decision

    net.conv1("G", [(NEW, MAR, -1, 0, 1.0), (NEW, SOL, 0, 0, 1.0)], -1.0)   # solid under the feet (diagnostic)

    A = 6.0                                                      # enemy 1-2 ahead, rows -1..+1, Mario standing
    taps = [(NEW, MAR, 0, -1, A), (NEW, SOL, 1, -1, A)]
    taps += [(NEW, ENE, di, dj, 1.0) for di in (-1, 0, 1) for dj in (0, 1)]
    net.conv1("T2", taps, -2 * A)

    net.conv1("T3", [(NEW, MAR, -1, -1, 1.0), (NEW, SOL, 0, -1, 1.0), (NEW, SOL, 0, 0, -1.0),
                     (NEW, SOL, 1, 0, -1.0)], -1.0)              # drop of 2 or more right ahead

    # ---- walls: three cases instead of the single T1 of step 1 ------------------------------
    # centre = the cell right of the feet; Mario at the left (0,-1), solid under him (1,-1)
    net.conv1("T1far", [(NEW, MAR, 0, -1, 1.0), (NEW, SOL, 1, -1, 1.0), (NEW, SOL, 0, 1, 1.0),
                        (NEW, SOL, 0, 0, -1.0)], -2.0)           # wall 2 ahead, cell between is free
    net.conv1("T1tall", [(NEW, MAR, 0, -1, 1.0), (NEW, SOL, 1, -1, 1.0), (NEW, SOL, 0, 0, 1.0),
                         (NEW, SOL, -1, 0, 1.0)], -3.0)          # adjacent wall, 2 or more high
    net.conv1("T1step", [(NEW, MAR, 0, -1, 1.0), (NEW, SOL, 1, -1, 1.0), (NEW, SOL, 0, 0, 1.0),
                         (1, MAR, 0, -1, 1.0), (1, SOL, 0, 0, 1.0),
                         (NEW, SOL, -1, 0, -2.0)], -4.0)         # adjacent wall 1 high, same picture 2 decisions ago
    # first decision of a hop from standstill at a 1-high step: Mario 1 row above his block, the step is now
    # below-ahead, in frame 2 he stood right below with the step next to him. centre = below-right of the feet.
    net.conv1("CUTSTEP", [(NEW, MAR, -1, -1, 1.0), (NEW, SOL, 0, 0, 1.0), (NEW, SOL, 1, -1, 1.0),
                          (2, MAR, 0, -1, 1.0), (2, SOL, 0, 0, 1.0),
                          (NEW, SOL, -1, 0, -2.0), (NEW, SOL, 0, -1, -2.0)], -4.0)

    # ---- pits ---------------------------------------------------------------------------------
    # Mario's feet with nothing solid under them (he is in the air). centre = the feet cell.
    net.conv1("Mair", [(NEW, MAR, 0, 0, 1.0), (NEW, SOL, 1, 0, -1.0), (NEW, MAR, 1, 0, -1.0)], 0.0)
    # first column of a pit, marked on row 12: empty, solid at its left, and the cell below is outside the map
    # (no class at all there, so "1 - sum of the 4 classes" is 1 only on the bottom row).
    taps = [(NEW, EMP, 0, 0, 1.0), (NEW, SOL, 0, -1, 1.0)] + [(NEW, c, 1, 0, -1.0) for c in (EMP, SOL, ENE, MAR)]
    net.conv1("PITL", taps, -1.0)

    # ---- conv3 --------------------------------------------------------------------------------
    summed = ("R", "F", "G", "T1far", "T1tall", "T1step", "T2", "T3", "CUTSTEP")
    for name in summed:
        net.conv3_sum("s" + name, {name: 1.0})
    # single cells kept at full resolution: channel "X_ab" at conv3 cell (R, C) = X at map cell (2R + a, 2C + b)
    for a in (0, 1):
        for b in (0, 1):
            net.conv3(f"Mair_{a}{b}", [("Mair", a, b, 1.0)])
    for b in (0, 1):
        net.conv3(f"PITL_0{b}", [("PITL", 0, b, 1.0)])

    def cell(name, r, c, wt):                                    # map cell (r, c) of a full-resolution feature
        return (f"{name}_{r % 2}{c % 2}", r // 2, c // 2, wt)

    # ---- linear 6 -----------------------------------------------------------------------------
    net.hidden("jump", [("sR", 1.0), ("sT1far", 1.0), ("sT1tall", 1.0), ("sT1step", 1.0), ("sT2", 1.0), ("sT3", 1.0),
                        ("sF", -10.0), ("sCUTSTEP", -10.0)])
    for name in summed:
        net.hidden("d" + name, [("s" + name, 1.0)])
    for x in range(0, 12):                                       # Mario's column
        terms = [cell("Mair", 8, x, 1.0), cell("Mair", 9, x, 1.0)]
        terms += [cell("PITL", 12, x + d, 1.0) for d in (4, 5, 6) if x + d <= 15]
        net.hidden(f"cutpit{x}", terms, -1.0)
    # ---- linear 8 -----------------------------------------------------------------------------
    net.out("jump", q1=1.0)
    for x in range(0, 12):
        net.out(f"cutpit{x}", q1=-10.0)
    net.w["8.bias"][0] = 0.5
    return net


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "work/try2.npz"
    net = build()
    w = net.save(out)
    json.dump({"hidden": list(net.h)}, open(out.replace(".npz", ".names.json"), "w"))
    print("saved", out, {k: int((v != 0).sum()) for k, v in w.items()}, "hidden units", len(net.h))
