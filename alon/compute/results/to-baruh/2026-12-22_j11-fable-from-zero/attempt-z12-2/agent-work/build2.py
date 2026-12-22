"""Builds the hand-designed network, version 2 and later.  Every weight is placed by a rule written here.

Usage:  python work/build2.py OUT.npz [key=value ...]      (options: see CFG)

Layers
------
conv `1`  : detectors anchored on Mario's feet cell in the newest map (3x3 neighbourhood, some shifted by a cell)
conv `3`  : pools each 2x2 block (kernel entries [1..2][1..2] -> every cell is read exactly once),
            clips counts to 0/1 (pairs of channels with bias 0 / -1), keeps the column parity where needed
Linear 6  : logic units (AND / AND-NOT) on the pooled detectors, some per Mario column
Linear 8  : Q[1] (right) = 0.5, Q[2] (right + A) = sum of the "press A" units, Q[3] / Q[4] = the same with B
            (preferred only next to a pit), everything else -10
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

CFG = dict(
    release=(4, 5, 6),   # rising and a pit starts this many columns ahead -> let go of A (short hop)
    near=(-2, 3),        # rising and a pit within these columns (inclusive) -> hold A whatever else
    run=(1, 2),          # pit this many columns ahead -> hold B
    stair=1,             # 1: a jump over a 1-cell step is a short hop (A released after the first decision)
    late=1,              # 1: emergency jump when Mario's centre is already past the pit edge
    ledge=1,             # 1: jump at the end of any platform; 0: only where the bottom row is empty (pit)
    e3=0,                # 1: also jump for an enemy 3 cells ahead
    pit_max_col=15,      # bottom-row columns right of this are never read as a pit
    norise=0,            # 1: no new press while an older map still shows Mario one row lower (he came up onto
                         #    a platform with A held; the press would do nothing and block the next one)
    okg2=0,              # 1: a press may start a jump only if Mario also stood (solid below) one decision ago;
                         #    0: only if he was in the same row one decision ago
    ledge2=0,            # 1: the "end of platform" jump needs solid below-left or two below (not on a single
                         #    floating block: there Mario just walks off)
    stair2=0,            # 1: in the air, a pit within 3 columns, the next column's top 2 rows below Mario and
                         #    his own column lower: he is already above the step -> release A (second chance
                         #    for the stair hop when a random action kept A held)
    float1=0,            # 1: a jump that starts on a single floating block is a short hop (never one of mine:
                         #    I walk off such blocks). Seen one decision later: Mario in the air with a one-cell
                         #    gap below him, and two below (or two below and one left) a solid cell that has no
                         #    solid under, left or right of it
    brake=0,             # 1: air brake. Mario in the air, not higher than in the two older maps (the jump is
                         #    over), nothing solid below / below-right / right of him, and an enemy on the ground
                         #    ahead: 3-5 columns if he is in rows 5-7, 2-4 columns if in rows 8-9; no pit from 7
                         #    columns behind to 4 ahead and no enemy from 4 columns behind to 1 ahead (then he
                         #    is jumping over a group): hold LEFT. He will come down in front of that enemy;
                         #    slower and shorter leaves time for the next jump (a jump off the second pipe that a
                         #    random action cut short otherwise lands 12-20 px before a Goomba).
                         #    2: also LEFT on the decision of landing when an enemy is 1-2 columns ahead
                         #    3: and no air brake when a wall stands on the ground 1-2 columns ahead (the enemy
                         #       is on its other side)
                         #    4: (dropped) the LEFT on landing also when another enemy is under / behind Mario
                         #    5: like 3, but an enemy exactly 1 column ahead no longer forbids the air brake
                         #       (only one under or up to 4 columns behind Mario does)
    d3=0,                # 1: rising and a 3-column pit starts exactly 3 columns ahead -> release A: seen one
                         #    decision after take-off this means take-off was about 3.4 columns before the pit,
                         #    where a full jump (5.25) ends in the pit and a hop (2.6) ends before it
    ledge6=0,            # 1: at the end of a platform 4 cells above the ground (Mario in row 6) jump only if an
                         #    enemy is ahead on the ground (1-7 columns) or a pit is within 3 columns; otherwise
                         #    walk off. A jump from that height is long, and with no enemy below it serves no
                         #    purpose (a random B before it makes it reach the first pit)
    waitw=0,             # 1: at a wall on the ground (row 10) with an enemy 6-7 columns ahead in row 10 (it is on
                         #    the other side): do not start the climb yet. Starting when it is at most 5 columns
                         #    away means it is under / behind Mario when he comes down on the other side, also
                         #    if a random action cuts the jump from the top short
    pit3short=0,         # 1: over the 2nd / 3rd column of a 3-column pit -> release A, so the running jump lands
                         #    about 80-100 px after take-off instead of 143
    noreason=0,          # 1: one decision after a take-off from flat ground (row 10): no enemy from 1 column
                         #    behind to 6 ahead and no pit near -> release A (a jump started by a random action
                         #    stays short). 2: also needs "no block to climb" (trial 005)
    sky=0,               # 1: on the ground (row 10), enemy 2-5 columns ahead, no solid 3 rows up within 5 columns
                         #    and no pit in view -> hold B (run-up) and jump already for an enemy 3 columns ahead:
                         #    a running jump (143 px) clears a whole group; under blocks it would only bump
    blk=0,               # 1: on the ground (row 10), a block 3 rows up and 2-3 columns ahead, nothing above
                         #    Mario, and an enemy 3-5 columns ahead -> jump now and get onto the block
)


def ch(frame, cls):
    return 4 * frame + cls


EMPTY, SOLID, ENEMY, MARIO = 0, 1, 2, 3
S3, E3, M3 = ch(3, SOLID), ch(3, ENEMY), ch(3, MARIO)
M2, M1, M0 = ch(2, MARIO), ch(1, MARIO), ch(0, MARIO)


def feat(c, r, col):
    return c * 56 + r * 8 + col


class Alloc:
    def __init__(self, n):
        self.n, self.used, self.names = n, 0, {}

    def __call__(self, name):
        assert self.used < self.n, name
        self.names[name] = self.used
        self.used += 1
        return self.used - 1


def build(**opts):
    cfg = dict(CFG)
    for k, v in opts.items():
        assert k in cfg, k
        cfg[k] = v
    base = dict(np.load(ROOT / "base.npz"))
    w = {k: np.zeros_like(v) for k, v in base.items()}
    W1, b1 = w["1.weight"], w["1.bias"]
    W3, b3 = w["3.weight"], w["3.bias"]
    W6, b6 = w["6.weight"], w["6.bias"]
    W8, b8 = w["8.weight"], w["8.bias"]
    c1, c3, h6 = Alloc(32), Alloc(64), Alloc(512)

    # ------------- conv 1: kernel entry [i, j] reads cell (y + i - 1, x + j - 1) -------------
    FEET = c1("FEET")            # Mario's lowest cell
    W1[FEET, M3, 1, 1] = 1
    W1[FEET, M3, 2, 1] = -1

    OKG = c1("OKG")              # stands (solid below) and was in this row one decision ago -> a press is fresh
    W1[OKG, M3, 1, 1] = 2
    W1[OKG, S3, 2, 1] = 2
    W1[OKG, M2, 1, :] = 2
    b1[OKG] = -5
    if cfg["norise"]:
        for m in (M2, M1, M0):
            W1[OKG, m, 2, :] = -2

    RISE = c1("RISE")            # in the air and one row lower in one of the 3 older maps (value 1..3)
    W1[RISE, M3, 1, 1] = 4
    for m in (M2, M1, M0):
        W1[RISE, m, 2, :] = 1
    W1[RISE, S3, 2, 1] = -4
    W1[RISE, M3, 2, 1] = -4
    b1[RISE] = -4

    TNEAR = c1("TNEAR")          # cell right of the feet is solid or an enemy
    W1[TNEAR, M3, 1, 1] = 1
    W1[TNEAR, S3, 1, 2] = 1
    W1[TNEAR, E3, 1, 2] = 1
    W1[TNEAR, M3, 2, 1] = -1
    b1[TNEAR] = -1

    TLEDGE = c1("TLEDGE")        # cell below-right of the feet is not solid
    if cfg["ledge2"]:            # ... and solid below-left or two below: not on a single floating block
        W1[TLEDGE, M3, 0, 1] = 3  # (this unit sits one cell below Mario; value = below-left + two-below)
        W1[TLEDGE, S3, 1, 2] = -3
        W1[TLEDGE, S3, 1, 0] = 1
        W1[TLEDGE, S3, 2, 1] = 1
        W1[TLEDGE, M3, 1, 1] = -3
        b1[TLEDGE] = -3
    else:
        W1[TLEDGE, M3, 1, 1] = 1
        W1[TLEDGE, S3, 2, 2] = -1
        W1[TLEDGE, M3, 2, 1] = -1

    S2 = ch(2, SOLID)
    GND3 = c1("GND3")            # Mario stands now: solid directly below his feet
    W1[GND3, M3, 1, 1] = 1
    W1[GND3, S3, 2, 1] = 1
    b1[GND3] = -1
    G2 = []                      # one decision ago Mario stood in this row, one cell left / here / one cell right
    for j in range(3):
        g = c1(f"G2_{j}")
        W1[g, M2, 1, j] = 1
        W1[g, S2, 2, j] = 1
        b1[g] = -1
        G2.append(g)

    TE2 = c1("TE2")              # enemy two cells right of the feet (unit sits on the cell between)
    W1[TE2, M3, 1, 0] = 1
    W1[TE2, E3, 1, 2] = 1
    W1[TE2, M3, 2, 0] = -1
    b1[TE2] = -1

    SOL = c1("SOL")              # copy of "solid"
    W1[SOL, S3, 1, 1] = 1

    STAIR = c1("STAIR")          # unit sits one cell below Mario: Mario in the air one row above the floor he left,
    W1[STAIR, M3, 0, 1] = 1      # the cell ahead of him empty, the cell below-ahead solid = top of a 1-cell step
    W1[STAIR, S3, 1, 2] = 1
    W1[STAIR, S3, 2, 1] = 1
    W1[STAIR, S3, 0, 2] = -1
    W1[STAIR, S3, 1, 1] = -1
    W1[STAIR, M3, 1, 1] = -1
    b1[STAIR] = -2

    STAIR2 = c1("STAIR2")        # unit one cell below Mario: cells ahead of him and below-ahead empty, the cell
    W1[STAIR2, M3, 0, 1] = 3     # two below-ahead solid, his own column empty down to there
    W1[STAIR2, S3, 2, 2] = 1
    for i, j in ((0, 2), (1, 2), (1, 1), (2, 1)):
        W1[STAIR2, S3, i, j] = -3
    W1[STAIR2, M3, 1, 1] = -3
    b1[STAIR2] = -3

    MAIR = c1("MAIR")            # unit one cell below Mario's feet: that cell is not solid (he is in the air)
    W1[MAIR, M3, 0, 1] = 1
    W1[MAIR, S3, 1, 1] = -1
    W1[MAIR, M3, 1, 1] = -1
    SFB = c1("SFB")              # a solid cell with nothing solid below, left or right: single floating block
    W1[SFB, S3, 1, 1] = 1
    for i, j in ((2, 1), (1, 0), (1, 2)):
        W1[SFB, S3, i, j] = -1

    FLAT1 = c1("FLAT1")          # unit one cell below Mario: Mario in the air one row above flat ground that goes
    W1[FLAT1, M3, 0, 1] = 3      # on one cell ahead, nothing in front of him
    W1[FLAT1, S3, 2, 1] = 1
    W1[FLAT1, S3, 2, 2] = 1
    for i, j in ((1, 2), (0, 2), (1, 1)):
        W1[FLAT1, S3, i, j] = -3
    W1[FLAT1, M3, 1, 1] = -3
    b1[FLAT1] = -4

    STALL = c1("STALL")          # Mario's feet, in the air, free below-left, below-right and right, not one row lower in
    W1[STALL, M3, 1, 1] = 4      # either of the two previous maps
    for i, j in ((2, 1), (2, 2), (1, 2), (2, 0)):     # (2, 0): below-left solid = maybe still standing on an edge
        W1[STALL, S3, i, j] = -4
    W1[STALL, M3, 2, 1] = -4
    for m in (M2, M1):
        W1[STALL, m, 2, :] = -2
    b1[STALL] = -3

    LEDGEB = c1("LEDGEB")        # unit one cell below Mario's feet: that cell is solid, the cell right of it is not
    W1[LEDGEB, M3, 0, 1] = 1
    W1[LEDGEB, S3, 1, 1] = 1
    W1[LEDGEB, S3, 1, 2] = -1
    b1[LEDGEB] = -1

    LATE = c1("LATE")            # nothing below Mario's cell, solid below-left, same row as one decision ago:
    W1[LATE, M3, 1, 1] = 1       # his centre has just passed an edge but he may still stand on it
    W1[LATE, S3, 2, 0] = 1
    W1[LATE, M2, 1, :] = 1
    W1[LATE, S3, 2, 1] = -1
    W1[LATE, M3, 2, 1] = -1
    b1[LATE] = -2

    FEETL = c1("FEETL")          # Mario's feet are one cell to the left of this cell
    W1[FEETL, M3, 1, 0] = 1
    W1[FEETL, M3, 2, 0] = -1
    ENR = c1("ENR")              # an enemy is one cell to the right of this cell
    W1[ENR, E3, 1, 2] = 1
    EN = c1("EN")                # copy of "enemy"
    W1[EN, E3, 1, 1] = 1

    # ------------- conv 3: output cell (r, c) pools input cells (2r..2r+1, 2c..2c+1) -------------
    if cfg["okg2"]:              # one unit per cell of the 2x2 block: stands now AND stood one decision ago
        ok = {}
        for i in (1, 2):
            for j in (1, 2):
                u = c3(f"OK_{i}{j}")
                W3[u, GND3, i, j] = 2
                for g in G2:
                    W3[u, g, i, j] = 1
                b3[u] = -2
                ok[(i, j)] = u
        OK_ALL = list(ok.values())
        OK_COL = {"e": [ok[(1, 1)], ok[(2, 1)]], "o": [ok[(1, 2)], ok[(2, 2)]]}
        OK_ROW10 = {"e": ok[(1, 1)], "o": ok[(1, 2)]}      # at conv-3 row 5 this is map row 10
    else:
        A_OK = c3("OK")
        W3[A_OK, OKG, 1:3, 1:3] = 1
        OK_ALL = [A_OK]
    A_T = c3("T")
    trig = [TNEAR, TE2] + ([TLEDGE] if cfg["ledge"] else [])
    for t in trig:
        W3[A_T, t, 1:3, 1:3] = 1
    if cfg["e3"]:                # FEETL at a cell and ENR at the cell right of it, same row -> enemy 3 ahead
        for i in (1, 2):
            for j in (0, 1):
                u = c3(f"E3_{i}{j}")
                W3[u, FEETL, i, j] = 1
                W3[u, ENR, i, j + 1] = 1
                b3[u] = -1
    A_R = {}
    for par, j in (("e", 1), ("o", 2)):       # Mario in an even / odd column
        a, b = c3("RISE" + par + "a"), c3("RISE" + par + "b")
        W3[a, RISE, 1:3, j] = 1
        W3[b, RISE, 1:3, j] = 1
        b3[b] = -1                            # a - b = min(RISE, 1)
        A_R[par] = (a, b)
    A_S = {"e": c3("SOLe"), "o": c3("SOLo")}
    W3[A_S["e"], SOL, 1, 1] = 1               # solid at (2r, 2c)
    W3[A_S["o"], SOL, 1, 2] = 1               # solid at (2r, 2c + 1)
    A_S2 = {"e": c3("SOL2e"), "o": c3("SOL2o")}
    W3[A_S2["e"], SOL, 2, 1] = 1              # solid at (2r + 1, 2c)
    W3[A_S2["o"], SOL, 2, 2] = 1              # solid at (2r + 1, 2c + 1)
    A_E = {"e": c3("ENe"), "o": c3("ENo")}
    W3[A_E["e"], EN, 1, 1] = 1                # enemy at (2r, 2c)
    W3[A_E["o"], EN, 1, 2] = 1                # enemy at (2r, 2c + 1)
    A_F = {"e": c3("FEETe"), "o": c3("FEETo")}
    W3[A_F["e"], FEET, 1:3, 1] = 1
    W3[A_F["o"], FEET, 1:3, 2] = 1
    if not cfg["okg2"]:
        A_OKC = {"e": c3("OKe"), "o": c3("OKo")}
        W3[A_OKC["e"], OKG, 1:3, 1] = 1
        W3[A_OKC["o"], OKG, 1:3, 2] = 1
        OK_COL = {"e": [A_OKC["e"]], "o": [A_OKC["o"]]}
        OK_ROW10 = A_OKC
    A_ST = c3("STAIR")
    W3[A_ST, STAIR, 1:3, 1:3] = 1
    A_ST2 = {"e": c3("STAIR2e"), "o": c3("STAIR2o")}
    W3[A_ST2["e"], STAIR2, 1:3, 1] = 1
    W3[A_ST2["o"], STAIR2, 1:3, 2] = 1
    A_FL = []                    # MAIR at a cell AND SFB at the cell below it or below-left of it
    for i in (0, 1):
        for j in (1, 2):
            for dj in (0, -1):
                u = c3(f"FLOAT_{i}{j}{dj}")
                W3[u, MAIR, i, j] = 1
                W3[u, SFB, i + 1, j + dj] = 1
                b3[u] = -1
                A_FL.append(u)
    A_FLAT = {"e": c3("FLAT1e"), "o": c3("FLAT1o")}   # read at conv-3 row 5: the unit's cell is in map row 10,
    W3[A_FLAT["e"], FLAT1, 1, 1] = 1                  # so Mario is in row 9
    W3[A_FLAT["o"], FLAT1, 1, 2] = 1
    A_STL = {}                   # STALL per cell of the 2x2 block (to read single map rows)
    for i in (1, 2):
        for j in (1, 2):
            u = c3(f"STALL_{i}{j}")
            W3[u, STALL, i, j] = 1
            A_STL[(i, j)] = u
    A_LAND = {}                  # stands now in (2r, 2c + j - 1) and did not stand in that row one decision ago
    for j in (1, 2):
        u = c3(f"LAND_{j}")
        W3[u, GND3, 1, j] = 1
        for g in G2:
            W3[u, g, 1, j] = -1
        A_LAND[j] = u
    A_LB = {"e": c3("LEDGEBe"), "o": c3("LEDGEBo")}   # read at conv-3 row 3: the unit's cell is in map row 7,
    W3[A_LB["e"], LEDGEB, 2, 1] = 1                   # so Mario stands in row 6
    W3[A_LB["o"], LEDGEB, 2, 2] = 1
    A_L = {"e": c3("LATEe"), "o": c3("LATEo")}
    W3[A_L["e"], LATE, 1:3, 1] = 1
    W3[A_L["o"], LATE, 1:3, 2] = 1

    # ------------- Linear 6 -------------
    def everywhere(unit, chan, value):
        for r in range(7):
            for c in range(8):
                W6[unit, feat(chan, r, c)] = value

    def column(unit, chans, c, value):        # a per-parity conv-3 channel summed over the rows of Mario column c
        for r in range(7):
            W6[unit, feat(chans["e" if c % 2 == 0 else "o"], r, c // 2)] = value

    def pit(unit, col, value):                # adds value * P[col], P = 1 - solid(bottom row, col)
        if 0 <= col <= cfg["pit_max_col"]:
            b6[unit] += value
            W6[unit, feat(A_S["e" if col % 2 == 0 else "o"], 6, col // 2)] -= value

    press, run, veto, brake = [], [], [], []
    H_JUMP = h6("JUMP")                       # stands, press is fresh, and a trigger
    for u in OK_ALL:
        everywhere(H_JUMP, u, 4)
    everywhere(H_JUMP, A_T, 1)
    if cfg["e3"]:
        for n, u in c3.names.items():
            if n.startswith("E3_"):
                everywhere(H_JUMP, u, 1)
    b6[H_JUMP] = -4
    press.append(H_JUMP)

    for c in range(16):                       # c = Mario's column
        par = "e" if c % 2 == 0 else "o"
        ra, rb = A_R[par]
        # U1 = rising AND NOT (pit where the jump would come down) AND NOT stair hop
        u1 = h6(f"U1_{c}")
        for r in range(7):
            W6[u1, feat(ra, r, c // 2)] = 3
            W6[u1, feat(rb, r, c // 2)] = -3
        b6[u1] = -1
        for k in cfg["release"]:
            pit(u1, c + k, -3)
        # U2 = rising AND pit under / just ahead AND NOT stair hop
        u2 = h6(f"U2_{c}")
        for r in range(7):
            W6[u2, feat(ra, r, c // 2)] = 6
            W6[u2, feat(rb, r, c // 2)] = -6
        b6[u2] = -6
        for k in range(cfg["near"][0], cfg["near"][1] + 1):
            pit(u2, c + k, 1)
        if cfg["stair"]:
            everywhere(u1, A_ST, -6)
            everywhere(u2, A_ST, -12)
        if cfg["float1"]:
            for f in A_FL:
                everywhere(u1, f, -6)
                everywhere(u2, f, -12)
        press += [u1, u2]
        if cfg["stair2"]:                     # Y: STAIR2 in column c AND a pit in columns c..c+3 -> no A
            y = h6(f"Y_{c}")
            column(y, A_ST2, c, 4)
            b6[y] = -4
            for k in range(1, 4):
                pit(y, c + k, 1)
            pit(y, c, -4)                     # never while Mario is over a pit column
            veto.append(y)
        if cfg["brake"]:                      # BRK: STALL in rows 5-7 of column c with an enemy at (10, c+3..c+5),
            jj = 1 if c % 2 == 0 else 2       #      or in rows 8-9 with an enemy at (10, c+2..c+4); no pit from 7
            for rows, kes in (((5, 6, 7), (3, 4, 5)), ((8, 9), (2, 3, 4))):   # columns behind to 4 ahead
                bk = h6(f"BRK_{c}_{rows[0]}")
                for row in rows:
                    W6[bk, feat(A_STL[(1 if row % 2 == 0 else 2, jj)], row // 2, c // 2)] = 4
                b6[bk] = -4
                for ke in kes:
                    ce = c + ke
                    if ce <= 15:
                        W6[bk, feat(A_E["e" if ce % 2 == 0 else "o"], 5, ce // 2)] = 1
                for d in range(-7, 5):
                    pit(bk, c + d, -4)
                for d in range(-4, 1 if cfg["brake"] == 5 else 2):   # an enemy under / just behind him: he is in
                    ce = c + d                # the middle of a jump over a group; do not shorten that
                    if 0 <= ce <= 15:
                        W6[bk, feat(A_E["e" if ce % 2 == 0 else "o"], 5, ce // 2)] = -4
                if cfg["brake"] >= 3:         # a wall on the ground 1-2 columns ahead: the enemy is behind it
                    for d in (1, 2):
                        cw = c + d
                        if cw <= 15:
                            W6[bk, feat(A_S["e" if cw % 2 == 0 else "o"], 5, cw // 2)] = -4
                brake.append(bk)
            if cfg["brake"] >= 2:             # LB: just landed in (10, c) (stands now, did not one decision ago),
                lb = h6(f"LB_{c}")            #     enemy at (10, c+1..c+2), no pit from 7 behind to 1 ahead -> left
                W6[lb, feat(A_LAND[jj], 5, c // 2)] = 4
                b6[lb] = -4
                for ke in (1, 2):
                    ce = c + ke
                    if ce <= 15:
                        W6[lb, feat(A_E["e" if ce % 2 == 0 else "o"], 5, ce // 2)] = 1
                for d in range(-7, 2):
                    pit(lb, c + d, -4)
                if cfg["brake"] != 4:         # not with an enemy under / just behind him (4: trial variant, dropped)
                    for d in range(-4, 1):
                        ce = c + d
                        if 0 <= ce <= 15:
                            W6[lb, feat(A_E["e" if ce % 2 == 0 else "o"], 5, ce // 2)] = -4
                brake.append(lb)
        if cfg["d3"]:                         # D3: rising in column c, pit in c+3, c+4, c+5 and not in c+2 -> no A
            dd = h6(f"D3_{c}")
            for r in range(7):
                W6[dd, feat(ra, r, c // 2)] = 4
                W6[dd, feat(rb, r, c // 2)] = -4
            b6[dd] = -6
            for k in (3, 4, 5):
                pit(dd, c + k, 1)
            pit(dd, c + 2, -4)
            veto.append(dd)
        if cfg["ledge6"]:                     # VL: ledge with Mario in (6, c), no enemy at (10, c+1..c+7),
            vl = h6(f"VL_{c}")                #     no pit in columns c+1..c+3 -> no A
            W6[vl, feat(A_LB[par], 3, c // 2)] = 4
            b6[vl] = -3
            for d in range(1, 8):
                ce = c + d
                if ce <= 15:
                    W6[vl, feat(A_E["e" if ce % 2 == 0 else "o"], 5, ce // 2)] = -4
            for d in range(1, 4):
                pit(vl, c + d, -4)
            veto.append(vl)
        if cfg["waitw"] and c + 6 <= 15:      # WAITW: stands in (10, c), solid at (10, c+1), enemy at (10, c+6..c+7)
            ww = h6(f"WAITW_{c}")
            W6[ww, feat(OK_ROW10[par], 5, c // 2)] = 4
            W6[ww, feat(A_S["e" if (c + 1) % 2 == 0 else "o"], 5, (c + 1) // 2)] = 4
            for ke in (6, 7):
                ce = c + ke
                if ce <= 15:
                    W6[ww, feat(A_E["e" if ce % 2 == 0 else "o"], 5, ce // 2)] = 1
            b6[ww] = -8
            veto.append(ww)
        if cfg["pit3short"]:                  # Z: Mario in column c and the bottom row empty in c-1..c+1 or c-2..c
            for lo in (-1, -2):
                z = h6(f"Z_{c}_{-lo}")
                column(z, A_F, c, 4)
                b6[z] = -6
                for d in range(lo, lo + 3):
                    pit(z, c + d, 1)
                veto.append(z)
        if cfg["noreason"]:                   # NR: FLAT1 with Mario in (9, c), no enemy at (10, c-1..c+6)
            nr = h6(f"NR_{c}")                #     [+ no solid at (7, c..c+3) if noreason = 2], no pit in c..c+3
            W6[nr, feat(A_FLAT[par], 5, c // 2)] = 4
            b6[nr] = -3
            for d in range(-1, 7):
                ce = c + d
                if 0 <= ce <= 15:
                    W6[nr, feat(A_E["e" if ce % 2 == 0 else "o"], 5, ce // 2)] = -4
            for d in range(0, 4):
                cb = c + d
                if cb <= 15 and cfg["noreason"] == 2:
                    W6[nr, feat(A_S2["e" if cb % 2 == 0 else "o"], 3, cb // 2)] = -4
                pit(nr, cb, -4)
            veto.append(nr)
        # V = Mario in column c AND a pit starts 1-2 columns ahead -> B
        v = h6(f"V_{c}")
        column(v, A_F, c, 4)
        b6[v] = -4
        for k in cfg["run"]:
            pit(v, c + k, 1)
        run.append(v)
        # PJ = stands in column c, press is fresh, pit in the next column (only needed when ledge = 0)
        if not cfg["ledge"]:
            pj = h6(f"PJ_{c}")
            for u in OK_COL[par]:
                for r in range(7):
                    W6[pj, feat(u, r, c // 2)] = 4
            b6[pj] = -4
            pit(pj, c + 1, 1)
            press.append(pj)
        # BLK = stands in row 10 of column c (fresh press) AND block at (7, c+2) or (7, c+3) AND enemy at
        #       (10, c+3..c+5) AND nothing at (7, c), (7, c+1): one 3-way AND per (block, enemy) pair
        if cfg["blk"]:
            for kb in (2, 3):
                for ke in (3, 4, 5):
                    if c + kb > 15 or c + ke > 15:
                        continue
                    u = h6(f"BLK_{c}_{kb}_{ke}")
                    W6[u, feat(OK_ROW10[par], 5, c // 2)] = 1
                    cb, ce = c + kb, c + ke
                    W6[u, feat(A_S2["e" if cb % 2 == 0 else "o"], 3, cb // 2)] = 1
                    W6[u, feat(A_E["e" if ce % 2 == 0 else "o"], 5, ce // 2)] = 1
                    for kn in (0, 1):
                        cn = c + kn
                        W6[u, feat(A_S2["e" if cn % 2 == 0 else "o"], 3, cn // 2)] = -3
                    b6[u] = -2
                    press.append(u)
        if cfg["sky"]:
            def clear_sky(u, k):              # -k for every solid at (7, c..c+5) and every pit column c-1..c+7
                for d in range(0, 6):
                    cc = c + d
                    if cc <= 15:
                        W6[u, feat(A_S2["e" if cc % 2 == 0 else "o"], 3, cc // 2)] -= k
                for d in range(-1, 8):
                    pit(u, c + d, -k)
            ru = h6(f"RUNE_{c}")              # feet in row 10 of column c, enemy at (10, c+2..c+5), clear sky
            W6[ru, feat(A_F[par], 5, c // 2)] = 4
            b6[ru] = -4
            for ke in (2, 3, 4, 5):
                ce = c + ke
                if ce <= 15:
                    W6[ru, feat(A_E["e" if ce % 2 == 0 else "o"], 5, ce // 2)] = 1
            clear_sky(ru, 4)
            run.append(ru)
            if c + 3 <= 15:
                es = h6(f"E3SKY_{c}")         # stands in row 10 (fresh press), enemy at (10, c+3), clear sky
                W6[es, feat(OK_ROW10[par], 5, c // 2)] = 1
                W6[es, feat(A_E["e" if (c + 3) % 2 == 0 else "o"], 5, (c + 3) // 2)] = 1
                b6[es] = -1
                clear_sky(es, 3)
                press.append(es)
        # HL = past the edge of a pit but maybe still standing -> press
        if cfg["late"]:
            hl = h6(f"HL_{c}")
            column(hl, A_L, c, 4)
            b6[hl] = -4
            pit(hl, c, 1)
            press.append(hl)

    # ------------- Linear 8 -------------
    b8[:] = -10.0
    b8[1], b8[2], b8[3], b8[4] = 0.5, 0.0, 0.4, -0.1
    for u in press:
        W8[2, u] = 1.0
        W8[4, u] = 1.0
    for v in run:
        W8[3, v] = 0.5
        W8[4, v] = 0.5
    for v in veto:
        W8[2, v] = -10.0
        W8[4, v] = -10.0
    for v in brake:                           # action 6 = left; its bias is -10, so one unit lifts it to +10
        W8[6, v] = 20.0
    return {k: v.astype(np.float32) for k, v in w.items()}


def parse(args):
    out = {}
    for a in args:
        k, v = a.split("=")
        out[k] = tuple(int(t) for t in v.split(",")) if k in ("release", "near", "run") else int(v)
    return out


if __name__ == "__main__":
    opts = parse(sys.argv[2:])
    np.savez(sys.argv[1], **build(**opts))
    print("wrote", sys.argv[1], opts)
