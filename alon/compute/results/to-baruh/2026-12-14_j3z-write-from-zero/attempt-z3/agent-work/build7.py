"""Step 7 = step 6 + (I) jump over a pit from the second observation in its last column, not the first.

Step 6 = step 5 + (H) no waiting decision after a landing where Mario is known to stand already.

Step 5 = step 4 + (F) do not rise into an enemy that is above-ahead + (G) 3-wide pit 3 columns ahead.

Step 4 = step 3 + (E) wait one decision before the enemy jump at the lone low block.

Step 3 = step 2 + (C) second release for stair hops + (D) do not land right in front of an enemy.

C and D are described at their weights below. A and B are unchanged from step 2:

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

    # C. second decision of the same hop (the first release can be overridden by a random action, then the old
    # network held the jump and flew into the pit): Mario 2 rows above the cell he stood in, the step top 2 rows
    # below-ahead, frame 1 shows him standing there next to the step, frame 2 one row higher in the same column.
    net.conv1("CUTSTEP2", [(NEW, MAR, -1, -1, 1.0), (NEW, SOL, 1, 0, 1.0), (1, MAR, 1, -1, 1.0), (1, SOL, 1, 0, 1.0),
                           (2, MAR, 0, -1, 1.0),
                           (NEW, SOL, 0, 0, -2.0), (NEW, SOL, 0, -1, -2.0), (NEW, SOL, 1, -1, -2.0)], -4.0)

    # D. plain copies of single cells, needed at full resolution by the "enemy ahead of the landing" units
    net.conv1("E3", [(NEW, ENE, 0, 0, 1.0)], 0.0)
    net.conv1("E2", [(2, ENE, 0, 0, 1.0)], 0.0)
    net.conv1("S3", [(NEW, SOL, 0, 0, 1.0)], 0.0)
    net.conv1("M2f", [(2, MAR, 0, 0, 1.0), (2, MAR, 1, 0, -1.0)], 0.0)      # Mario's feet cell in frame 2
    taps = [(NEW, EMP, 0, 0, 1.0)] + [(NEW, c, 1, 0, -1.0) for c in (EMP, SOL, ENE, MAR)]
    net.conv1("PIT", taps, 0.0)                                              # any empty cell of row 12 = pit column

    # E. copies needed by the "wait" units: Mario's feet standing on solid (frame 3), solid cells of frame 2,
    # and "Mario was in this same row in frames 1 and 2" (he has been walking, did not just land).
    net.conv1("Mg", [(NEW, MAR, 0, 0, 1.0), (NEW, SOL, 1, 0, 1.0)], -1.0)
    net.conv1("S2", [(2, SOL, 0, 0, 1.0)], 0.0)
    net.conv1("S1", [(1, SOL, 0, 0, 1.0)], 0.0)
    net.conv1("M1f", [(1, MAR, 0, 0, 1.0), (1, MAR, 1, 0, -1.0)], 0.0)
    taps = [(NEW, MAR, 0, 0, 1.0)] + [(f, MAR, 0, dj, 1.0) for f in (1, 2) for dj in (-1, 0, 1)]
    net.conv1("STAB", taps, -2.0)

    # F. enemy 1 or 2 rows above Mario and 1 or 2 columns ahead (a Goomba walking on the bricks he would rise
    # beside): rising on would put him next to it. centre = up-right of Mario's cell; value = number of enemies.
    taps = [(NEW, MAR, 1, -1, 4.0)] + [(NEW, ENE, di, dj, 1.0) for di in (-1, 0) for dj in (0, 1)]
    net.conv1("ENUP", taps, -4.0)

    # H. kinds of landing, read from the frames (centre of both filters = the cell above the feet):
    # FAST = frame 2 one row above the feet, frame 1 higher than that, frame 0 not on that row either
    #        (he came down at least one row per decision). Probe trial (call 005): a press at such a landing
    #        observation started a jump in 474 of 478 cases, also after a bumped jump (35 of 35).
    taps = [(NEW, MAR, 1, 0, 1.0)] + [(2, MAR, 0, dj, 1.0) for dj in (-1, 0, 1)]
    taps += [(1, MAR, di, dj, -1.0) for di in (0, 1) for dj in (-1, 0, 1)] + [(0, MAR, 0, dj, -1.0) for dj in (-1, 0, 1)]
    net.conv1("FAST", taps, -1.0)
    # SLOW1 = frames 0, 1, 2 all one row above the feet (landing of the small bounce after a stomp, or a step down).
    #        On the ground row a press started a jump in 16 of 16 cases; on blocks only 11 of 35, so the units
    #        that use it are tied to row 10.
    taps = [(NEW, MAR, 1, 0, 1.0)] + [(f, MAR, 0, dj, 1.0) for f in (0, 1, 2) for dj in (-1, 0, 1)]
    net.conv1("SLOW1", taps, -3.0)
    # one decision after a FAST landing (rows r-2, r-1, r, r in frames 0..3)
    taps = [(NEW, MAR, 1, 0, 1.0)] + [(2, MAR, 1, dj, 1.0) for dj in (-1, 0, 1)]
    taps += [(1, MAR, 0, dj, 1.0) for dj in (-1, 0, 1)] + [(0, MAR, -1, dj, 1.0) for dj in (-1, 0, 1)]
    net.conv1("REL1", taps, -3.0)
    # the enemy trigger as it was in frame 2, and "T2 minus 1" (so that T2 - T2m1 is 1 for any number of enemies)
    A = 6.0
    taps = [(2, MAR, 0, -1, A), (2, SOL, 1, -1, A)] + [(2, ENE, di, dj, 1.0) for di in (-1, 0, 1) for dj in (0, 1)]
    net.conv1("T2p", taps, -2 * A)
    taps = [(NEW, MAR, 0, -1, A), (NEW, SOL, 1, -1, A)] + [(NEW, ENE, di, dj, 1.0) for di in (-1, 0, 1) for dj in (0, 1)]
    net.conv1("T2m1", taps, -2 * A - 1)

    # ---- pits ---------------------------------------------------------------------------------
    # Mario's feet with nothing solid under them (he is in the air). centre = the feet cell.
    net.conv1("Mair", [(NEW, MAR, 0, 0, 1.0), (NEW, SOL, 1, 0, -1.0), (NEW, MAR, 1, 0, -1.0)], 0.0)
    # first column of a pit, marked on row 12: empty, solid at its left, and the cell below is outside the map
    # (no class at all there, so "1 - sum of the 4 classes" is 1 only on the bottom row).
    taps = [(NEW, EMP, 0, 0, 1.0), (NEW, SOL, 0, -1, 1.0)] + [(NEW, c, 1, 0, -1.0) for c in (EMP, SOL, ENE, MAR)]
    net.conv1("PITL", taps, -1.0)

    # ---- conv3 --------------------------------------------------------------------------------
    summed = ("R", "F", "G", "T1far", "T1tall", "T1step", "T2", "T3", "CUTSTEP", "CUTSTEP2", "STAB", "ENUP",
              "FAST", "SLOW1", "REL1", "T2p", "T2m1")
    for name in summed:
        net.conv3_sum("s" + name, {name: 1.0})
    # single cells kept at full resolution: channel "X_ab" at conv3 cell (R, C) = X at map cell (2R + a, 2C + b)
    for a in (0, 1):
        for b in (0, 1):
            net.conv3(f"Mair_{a}{b}", [("Mair", a, b, 1.0)])
    for b in (0, 1):
        net.conv3(f"PITL_0{b}", [("PITL", 0, b, 1.0)])
        for name in ("E3", "E2", "S3", "PIT"):                   # only needed on even rows (10 and 12)
            net.conv3(f"{name}_0{b}", [(name, 0, b, 1.0)])
        for a in (0, 1):
            net.conv3(f"M2f_{a}{b}", [("M2f", a, b, 1.0)])
        net.conv3(f"Mg_0{b}", [("Mg", 0, b, 1.0)])               # row 10
        net.conv3(f"S3_1{b}", [("S3", 1, b, 1.0)])               # odd rows (row 7)
        net.conv3(f"S2_1{b}", [("S2", 1, b, 1.0)])
        net.conv3(f"S1_1{b}", [("S1", 1, b, 1.0)])
        net.conv3(f"M1f_0{b}", [("M1f", 0, b, 1.0)])             # row 10

    def cell(name, r, c, wt):                                    # map cell (r, c) of a full-resolution feature
        return (f"{name}_{r % 2}{c % 2}", r // 2, c // 2, wt)

    # ---- linear 6 -----------------------------------------------------------------------------
    # two units since step 5: "jump" = standing triggers, "hold" = rising. ENUP and the stair releases only
    # switch the holding off; a standing trigger (e.g. a Goomba falling in front of Mario) is not affected.
    # H: "jump" = walls and drops, as before (F = fell during the last decision blocks them for one decision;
    # waiting costs nothing there). "jumpE" = the enemy trigger: F does not block it after a FAST landing.
    net.hidden("jump", [("sT1far", 1.0), ("sT1tall", 1.0), ("sT1step", 1.0), ("sT3", 1.0), ("sF", -10.0)])
    net.hidden("jumpE", [("sT2", 1.0), ("sF", -10.0), ("sFAST", 10.0)])
    # one decision after a FAST landing at which the enemy trigger was on, Mario is still on the same row: the
    # press did not start a jump (the 1 % where he was not down yet), A is held -> let go for this one decision.
    net.hidden("letgo", [("sREL1", 8.0), ("sT2p", 1.0)], -8.0)
    net.hidden("hold", [("sR", 1.0), ("sF", -10.0), ("sCUTSTEP", -10.0), ("sCUTSTEP2", -10.0), ("sENUP", -10.0)])
    for name in summed:
        net.hidden("d" + name, [("s" + name, 1.0)])
    for x in range(0, 12):                                       # Mario's column
        terms = [cell("Mair", 8, x, 1.0), cell("Mair", 9, x, 1.0)]
        terms += [cell("PITL", 12, x + d, 1.0) for d in (4, 5, 6) if x + d <= 15]
        net.hidden(f"cutpit{x}", terms, -1.0)
    # G. the same for a pit that starts 3 columns ahead and is 3 wide (its 3rd column is pit too): there the
    # full jump (84 px) cannot reach the far side (it needs 92-108) while the short one lands 42 px on, which is
    # before the edge for 6 of the 16 px of Mario's position. For a 2-wide pit nothing changes (full jump clears).
    for x in range(0, 11):
        terms = [cell("Mair", 8, x, 1.0), cell("Mair", 9, x, 1.0), cell("PITL", 12, x + 3, 1.0), cell("PIT", 12, x + 5, 1.0)]
        net.hidden(f"cutpitw{x}", terms, -2.0)
    # D. "cute{x}_{x2}": Mario in the air on row 6 or 7 in column x and in frame 2 also on row 6 or 7 (so it is the
    # 4th..8th decision of a jump from the ground: rows of a jump are 9,8,7,7,6,6,6,6), a ground enemy exactly 5
    # columns ahead now, and in frame 2 (Mario then in column x2 = x-1, x or x+1) that enemy was still 6 or 7
    # columns ahead and none was 5 ahead: it has just come within 5 columns, so it is 78-96 px away.
    # (At the 3rd decision the full jump still reaches such an enemy and lands on it, so nothing is cut there.) A jump released now lands about 5 decisions later = 47 px nearer to a walking Goomba, i.e.
    # 31-49 px in front of it: room for a new jump. Holding on would land 5-25 px in front of it (measured: the
    # second pair of the 4-Goomba group). Not when another enemy is 3-4 columns ahead (it would be at the landing
    # spot), not with a pipe or step on the ground under Mario or within 5 columns ahead (the jump is needed for it), not near a pit.
    for x in range(0, 11):
        for x2 in (x - 1, x, x + 1):
            if x2 < 0:
                continue
            terms = [cell("Mair", 6, x, 1.0), cell("Mair", 7, x, 1.0), cell("E3", 10, x + 5, 1.0)]
            terms += [cell("M2f", r, x2, 1.0) for r in (6, 7)]
            terms += [cell("E2", 10, x2 + d, 0.5) for d in (6, 7) if x2 + d <= 15]
            terms += [cell("E2", 10, x2 + 5, -5.0)] if x2 + 5 <= 15 else []
            terms += [cell("E3", 10, x + d, -5.0) for d in (3, 4)]
            terms += [cell("S3", 10, x + d, -5.0) for d in (-1, 0, 1, 2, 3, 4, 5) if x + d >= 0]
            terms += [cell("PIT", 12, x + d, -5.0) for d in range(-2, 6) if 0 <= x + d <= 15]
            net.hidden(f"cute{x}_{x2}", terms, -3.0)
    # E. "wait{x}_{x2}_{x1}": Mario stands on the ground (row 10) in column x (x2, x1 = his columns in frames 2, 1)
    # and was on this row in frames 1 and 2; a block 3 rows above him is ONE column ahead now and in frame 2 but
    # was TWO columns ahead in frame 1: he entered the column before the block one decision ago, so he is 7-14 px
    # into it. No block right above him. Enemies exactly 2 and 4 columns ahead (a Goomba pair), and in frame 2
    # none was 1 or 2 ahead (the first one has only just come within 2 columns).
    # Measured in calls 001/002 at the lone brick (x 1504-1520): in exactly this phase (take-off x 1490-1492) the
    # jump bumps the brick, is over after 5 decisions and Mario comes down in the 23 px between the two Goombas
    # (4 of 5 died); take-offs one decision later (x 1495-1501) pass the brick without a bump and land behind
    # the second Goomba (6 of 6 lived). So: wait one decision. Output weight -1: it only cancels a jump unit
    # of 1 (the enemy trigger alone); next decision frame 2 has the enemy 2 ahead and the unit is off.
    for x in range(0, 11):
        for x2 in (x - 1, x, x + 1):
            for x1 in (x - 1, x, x + 1):
                if x2 < 0 or x1 < 0 or x1 + 2 > 15:
                    continue
                terms = [cell("Mg", 10, x, 1.0), cell("S3", 7, x + 1, 1.0), cell("E3", 10, x + 2, 1.0),
                         cell("E3", 10, x + 4, 1.0), cell("M2f", 10, x2, 1.0), cell("S2", 7, x2 + 1, 1.0),
                         cell("M1f", 10, x1, 1.0), cell("S1", 7, x1 + 2, 1.0), ("sSTAB", 1.0)]
                terms += [cell("S3", 7, x, -5.0), cell("E3", 10, x + 1, -5.0), cell("E3", 10, x + 3, -5.0)]
                terms += [cell("E2", 10, x2 + d, -5.0) for d in (1, 2)]
                net.hidden(f"wait{x}_{x2}_{x1}", terms, -8.0)
    # ---- linear 8 -----------------------------------------------------------------------------
    for x in range(0, 15):
        # FAST landing on the ground in the last column before a pit: jump at once (a decision later Mario may be
        # past the edge already)
        net.hidden(f"pitnow{x}", [cell("Mg", 10, x, 1.0), cell("PIT", 12, x + 1, 1.0), ("sFAST", 1.0)], -2.0)
    for x in range(0, 16):
        # bounce landing on the ground with an enemy within 2 columns: jump at once
        net.hidden(f"bnc{x}", [cell("Mg", 10, x, 1.0), ("sSLOW1", 1.0), ("sT2", 1.0), ("sT2m1", -1.0)], -2.0)
    # I. The pit jump. A jump released by a random action after k decisions is only 7 (k + 5) px long. From the
    # first observation in the last ground column (Mario 0-7 px into it) the 3-wide pit needs 53-60 px: a
    # release at decision 1 or 2 (and 3 for the first 4 px) falls in. One decision later (7-14 px into the column)
    # it needs 46-53 px: only a release at decision 1 (and 2 for the first 4 px) falls in.
    # "pwait{x}_{x2}": Mario stands in the last column before a pit (pit below-ahead) and in frame 2 the column
    # ahead of him still had ground (he entered the last column during the last decision) -> cancel the drop
    # trigger once (weight -1 against a jump unit of 1). Next decision frame 2 shows the pit ahead: no wait.
    for x in range(0, 15):
        for x2 in (x - 1, x, x + 1):
            if x2 < 0 or x2 + 1 > 15:
                continue
            net.hidden(f"pwait{x}_{x2}", [cell("Mg", 10, x, 1.0), cell("PIT", 12, x + 1, 1.0),
                                          cell("M2f", 10, x2, 1.0), cell("S2", 11, x2 + 1, 1.0)], -3.0)
    # "over{x}": last chance if the jump at the second observation was taken away by a random action: Mario is
    # still on the ground row but his column is already the pit (he stands on the edge with his back foot, up to
    # about 4 px past it), ground right behind him, same row in frames 1 and 2 -> press.
    for x in range(1, 16):
        net.hidden(f"over{x}", [cell("Mair", 10, x, 1.0), cell("PIT", 12, x, 1.0), cell("S3", 11, x - 1, 1.0),
                                ("sSTAB", 1.0)], -3.0)
    net.out("jump", q1=1.0)
    net.out("jumpE", q1=1.0)
    net.out("hold", q1=1.0)
    net.out("letgo", q1=-10.0)
    for name in list(net.h):
        if name.startswith("pitnow") or name.startswith("bnc") or name.startswith("over"):
            net.out(name, q1=10.0)
        if name.startswith("pwait"):
            net.out(name, q1=-1.0)
    for x in range(0, 12):
        net.out(f"cutpit{x}", q1=-10.0)
    for name in net.h:
        if name.startswith("cute"):
            net.out(name, q1=-20.0)
        if name.startswith("wait"):
            net.out(name, q1=-1.0)
        if name.startswith("cutpitw"):
            net.out(name, q1=-10.0)
    net.w["8.bias"][0] = 0.5
    return net


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "work/try7.npz"
    net = build()
    w = net.save(out)
    json.dump({"hidden": list(net.h)}, open(out.replace(".npz", ".names.json"), "w"))
    print("saved", out, {k: int((v != 0).sum()) for k, v in w.items()}, "hidden units", len(net.h))
