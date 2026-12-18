"""Design 7 = design 6 + an earlier first chance at the 2-wide pits.
python work/design7.py -> work/try7.npz.   Rules are explained in work/why2.md ... why7.md.  `ref()` is the same policy written directly as booleans (used by check2.py).
"""
import sys

import numpy as np

sys.path.insert(0, "work")
from netlib import ENEMY, MARIO, SOLID, T0, T1, T2, T3, Net

MR = range(0, 11)        # Mario rows handled (10 = standing on the ground)
MC = range(3, 14)        # Mario columns handled (seen so far: 3..12)
EROWS = range(0, 7)      # enemy rows looked at while rising: my row and the 6 below
NEAR, ZONE, NEXT = (0, 1, 2), (3, 4, 5), 6        # enemy columns ahead of Mario
W_NEAR, W_ZONE = 1, 5
PIT_AHEAD = (0, 1, 2, 3)
PITPRESS_ROWS = (6, 10)        # rows from which a pit is ever jumped (ground = 10, top of the stairs = 6)
LETGO_ROWS = range(6, 10)      # rows of a Mario who is rising from the ground
LEDGE_ROWS, LEDGE_COLS = (7,), range(4, 14)   # standing on the top of the 3-high pipe
GROUND = 10                    # Mario row when he stands on the ground
CEIL_ROWS = (9,)               # first row of a jump from the ground (the low blocks are in row 7)
SC = range(5, 13)              # Mario columns for the special-place rules (he is in column 7-11 at all of them)


def build():
    n = Net()
    row3 = lambda frame, cls, dr, wt: [(frame, cls, dr, dc, wt) for dc in (-1, 0, 1)]

    # ---------------- conv 1: local detectors ----------------
    n.conv1("S", [(T0, SOLID, 0, 0, 1)])
    n.conv1("E", [(T0, ENEMY, 0, 0, 1)])
    # GJ: Mario here, solid below, same row one decision ago, not one row lower 2 or 3 decisions ago
    n.conv1("GJ", [(T0, MARIO, 0, 0, 1), (T0, SOLID, 1, 0, 1)] + row3(T1, MARIO, 0, 1)
            + row3(T2, MARIO, 1, -1) + row3(T3, MARIO, 1, -1), bias=-2)
    # AHa / AHb: airborne (lowest Mario cell, nothing solid below) and rose one row during the last /
    #            the one-before-last decision
    air = [(T0, MARIO, 0, 0, 1), (T0, MARIO, 1, 0, -1), (T0, SOLID, 1, 0, -1)]
    n.conv1("AHa", air + row3(T1, MARIO, 1, 1), bias=-1)
    n.conv1("AHb", air + row3(T2, MARIO, 1, 1) + row3(T1, MARIO, 1, -1), bias=-1)
    # PIT (row 12): no ground in this column now.   PIT1: the same one decision ago.
    n.conv1("PIT", [(T0, SOLID, 0, 0, -1), (T0, SOLID, -1, 0, -1)], bias=1)
    n.conv1("PIT1", [(T1, SOLID, 0, 0, -1), (T1, SOLID, -1, 0, -1)], bias=1)
    # G1, at the cell where Mario WAS one decision ago: he stood there (solid below, in that frame), he is still in
    #     that row now, and he was not one row lower 2 or 3 decisions ago.
    n.conv1("G1", [(T1, MARIO, 0, 0, 1), (T1, SOLID, 1, 0, 1)] + row3(T0, MARIO, 0, 1)
            + row3(T2, MARIO, 1, -1) + row3(T3, MARIO, 1, -1), bias=-2)
    # GL2 "came down slowly": Mario here, solid below, and he was one row higher both 1 and 2 decisions ago
    #     (that is what the end of a stomp bounce looks like; a real fall crosses a row per decision)
    n.conv1("GL2", [(T0, MARIO, 0, 0, 1), (T0, SOLID, 1, 0, 1)] + row3(T1, MARIO, -1, 1) + row3(T2, MARIO, -1, 1), bias=-3)
    # PIT3: no ground in this column three decisions ago (row 12).
    n.conv1("PIT3", [(T3, SOLID, 0, 0, -1), (T3, SOLID, -1, 0, -1)], bias=1)
    # G3, at the cell where Mario stood THREE decisions ago (solid below him in that frame); he is in that row now and
    #     was one decision ago (so he has been walking on the flat since).
    n.conv1("G3", [(T3, MARIO, 0, 0, 1), (T3, SOLID, 1, 0, 1)] + row3(T0, MARIO, 0, 1) + row3(T1, MARIO, 0, 1), bias=-3)
    # WP "press for a wall": Mario here, solid below, solid in the next cell of his row, he has been in this row for
    #     the last 2 decisions (=> at least one decision of release on the ground after any landing) and he was not
    #     one row lower 3 decisions ago.
    n.conv1("WP", [(T0, MARIO, 0, 0, 1), (T0, SOLID, 1, 0, 1), (T0, SOLID, 0, 1, 1)] + row3(T1, MARIO, 0, 1)
            + row3(T2, MARIO, 0, 1) + row3(T3, MARIO, 1, -1), bias=-4)
    # WH1a/b "keep holding, wall still at my height": AHa/AHb and solid in the next cell of my row
    n.conv1("WH1a", air + row3(T1, MARIO, 1, 1) + [(T0, SOLID, 0, 1, 1)], bias=-2)
    n.conv1("WH1b", air + row3(T2, MARIO, 1, 1) + row3(T1, MARIO, 1, -1) + [(T0, SOLID, 0, 1, 1)], bias=-2)
    # WH2a/b "keep holding, top of a HIGH wall just below my height", written at the cell under Mario:
    #     Mario right above this cell, this cell free, he was in this row 1 (a) / 2 (b) decisions ago, solid to the
    #     right of this cell, and nothing solid under this cell (floor far below => pipe, not a stair step)
    under = [(T0, MARIO, -1, 0, 1), (T0, MARIO, 0, 0, -1), (T0, SOLID, 0, 0, -1), (T0, SOLID, 0, 1, 1), (T0, SOLID, 1, 0, -1)]
    n.conv1("WH2a", under + row3(T1, MARIO, 0, 1), bias=-2)
    n.conv1("WH2b", under + row3(T2, MARIO, 0, 1) + row3(T1, MARIO, 0, -1), bias=-2)

    # ---------------- conv 3: carry the maps at full resolution ----------------
    n.carry("S", [("S", 1)])
    n.carry("E", [("E", 1)])
    n.carry("GJ", [("GJ", 1)])
    n.carry("AH", [("AHa", 1), ("AHb", 1)])
    n.carry("PIT", [("PIT", 1)])
    n.carry("PIT1", [("PIT1", 1)])
    n.carry("G1", [("G1", 1)])
    n.carry("WP", [("WP", 1)])
    n.carry("WH", [("WH1a", 1), ("WH1b", 1), ("WH2a", 1), ("WH2b", 1)])
    n.carry("GL2", [("GL2", 1)])
    n.carry("PIT3", [("PIT3", 1)])
    n.carry("G3", [("G3", 1)])

    # ---------------- Linear 6 ----------------
    for label, name in (("wall", "WP"), ("wallhold", "WH")):      # two units that are not gated: detector anywhere
        u = len(n.units)
        for y in range(13):
            for x in range(16):
                n.w["6.weight"][u, n.feat(name, y, x)] = 1.0
        n.w["8.weight"][1, u] = 1.0
        n.units.append((label, -1, -1))

    for r in MR:
        for c in MC:
            # PRESS: standing, enemy 1-2 cells ahead in my row
            n.rule("press", "GJ", r, c, [("E", r, c + 1, 1), ("E", r, c + 2, 1)])
            # PIT PRESS: one decision ago I stood at (r, c) and the next column had no ground already then
            if r in PITPRESS_ROWS:
                n.rule("pitpress", "G1", r, c, [("PIT1", 12, c + 1, 1)])
                # PIT EARLY (new): three decisions ago I stood at (r, c) and a 2-wide pit began 2 columns ahead (pit in
                # +2, none in +1 and +4). I have walked 21 px since, so my centre is now at least 5 px into the last ground
                # column: press. When a map falls on 5-6 px this is one decision before the usual press, which then
                # still exists as a second chance; a 1-decision hop from there already clears a 2-wide pit.
                n.rule("pitearly", "G3", r, c, [("PIT3", 12, c + 2, 1), ("PIT3", 12, c + 4, -1), ("PIT3", 12, c + 1, -1)])
            # HOLD for enemies while rising (enemies in my row or up to 6 rows below):
            #   one 0-2 cells ahead -> hold (not yet past it)
            #   one 3-5 cells ahead -> hold (letting go now would bring me down just in front of it)
            terms = [("E", r + dr, c + dc, wt) for dr in EROWS for cols, wt in ((NEAR, W_NEAR), (ZONE, W_ZONE)) for dc in cols]
            n.rule("holden", "AH", r, c, terms)
            # LOW CEILING (output weight -50 like "let go"): rising, solid 2 rows above me AND above the columns before
            # and after me (inside a ceiling at least 3 blocks wide) -> release. A held jump that bumps is SHORTER
            # (5 decisions in the air) than a 1-decision hop (6; it stays below the blocks).
            if r in CEIL_ROWS and c in SC:
                n.rule("ceiling", "AH", r, c, [("S", r - 2, c - 1, 1), ("S", r - 2, c, 1), ("S", r - 2, c + 1, 1)],
                       out_weight=-50.0, bias=-2.0)
                # PRE-HOP 3, second decision: still under the first of the four blocks -> keep A down, so that this
                # hop bumps and is down after 5 decisions (x ~2718), one decision before the usual press at the pair.
                n.rule("prehop3h", "AH", r, c, [("S", 7, c + d, 1) for d in (0, 1, 2, 3)] + [("S", 7, c - 1, -1), ("S", 7, c + 4, -1)],
                       bias=-3.0)
            # LET GO (output weight -50, overrules the holds): rising, an enemy 0-2 cells ahead AND another one exactly
            #   6 cells ahead, none 3-5 ahead, open ground in between (no solid in row 10 in the next 5 columns) and
            #   no pit near: come down between the two groups and jump again, instead of flying on into the second one.
            if r in LETGO_ROWS:
                terms = [("E", r + dr, c + dc, 1) for dr in EROWS for dc in NEAR]
                terms += [("E", r + dr, c + NEXT, 2) for dr in EROWS]
                terms += [("E", r + dr, c + dc, -3) for dr in EROWS for dc in ZONE]
                terms += [("S", 10, c + dc, -3) for dc in range(1, 6)]
                terms += [("PIT", 12, c + d, -3) for d in PIT_AHEAD]
                n.rule("letgo", "AH", r, c, terms, out_weight=-50.0, bias=-2.0)
            # HOLD while rising over / before a pit, unless a step top is right below-ahead (hopping up the stairs).
            # New: "- PIT(c+5)": a pit that starts 3 columns ahead and is 3 wide is out of reach of a full jump
            # (84 px); then do not hold, come down before the edge and jump it properly.
            n.rule("holdpit", "AH", r, c, [("PIT", 12, c + d, 1) for d in PIT_AHEAD] + [("PIT", 12, c + 5, -1), ("S", r + 1, c + 1, -4)])
            # LEDGE (new): standing on a pipe top, no floor in the next column, a lone enemy 3-4 cells ahead on lower
            # ground (walking off would land me right in front of it) -> jump off instead and fly over it.
            if r in LEDGE_ROWS and c in LEDGE_COLS:
                terms = [("E", r + dr, c + dc, 1) for dr in range(1, 5) for dc in (3, 4)]
                terms += [("E", r + dr, c + dc, -3) for dr in range(0, 5) for dc in (0, 1, 2)]
                terms += [("S", r + 1, c + 1, -3)]
                n.rule("ledge", "GJ", r, c, terms)
            if r == GROUND and c in SC:
                # PRE-HOP (new): on the ground, a pit exactly 5, 6 AND 7 columns ahead (= the 3-wide pit, 73-80 px
                # away): start a 1-decision hop now. It lands 29-36 px before the edge, well before the real jump, and
                # while he is in the air a forced random A cannot start a hop from the 37-50 px zone, from which
                # neither a hop nor a full jump gets him across.
                n.rule("prehop", "GJ", r, c, [("PIT", 12, c + d, 1) for d in (5, 6, 7)], bias=-2.0)
                # PRE-HOP 2 (new): the place 4 columns before the double Goomba pair, recognised by its blocks:
                # a single block 3 rows up in the next column (none above me, none in the column after) and bricks
                # 7 rows up in columns +4, +5, +6. Recorded maps: true only for x 1864-1880. A 1-decision hop from
                # there lands at x ~1908; a forced random A between x 1882 and 1905 (first pair 4-5 cells away) is
                # lethal on the ground and harmless in the air.
                n.rule("prehop2", "GJ", r, c, [("S", 7, c + 1, 1), ("S", 3, c + 4, 1), ("S", 3, c + 5, 1), ("S", 3, c + 6, 1),
                                               ("S", 7, c, -1), ("S", 7, c + 2, -1)], bias=-3.0)
                # PRE-HOP 3 (new): standing under the first of exactly four low blocks in a row (block above me and in
                # columns +1, +2, +3, none in -1 and +4). Recorded maps: true only for x 2681-2695, just before the last
                # Goomba pair shows up. A hop from there (the low-ceiling rule keeps it a 1-decision hop) is down at
                # x ~2725; a forced random A between x 2695 and 2716 is lethal on the ground (see why6.md).
                n.rule("prehop3", "GJ", r, c, [("S", 7, c + d, 1) for d in (0, 1, 2, 3)] + [("S", 7, c - 1, -1), ("S", 7, c + 4, -1)],
                       bias=-3.0)
                # BOUNCE PRESS (new): just down from a stomp bounce and an enemy in the very next cell: press at once
                # (waiting for the usual "stood here one decision" is too late there).
                n.rule("bounce", "GL2", r, c, [("E", r, c + 1, 1)])
    return n


def ref(stack):
    """-> dict of rule name -> bool, for one (4,13,16) stack; written from the rules, not from the weights."""
    S, E, S1 = stack[3] == 1, stack[3] == 2, stack[2] == 1
    M0, M1, M2, M3 = (stack[3 - k] == 3 for k in range(4))
    out = dict(wall=False, wallhold=False, press=False, pitpress=False, holden=False, holdpit=False, letgo=False,
               ledge=False, prehop=False, bounce=False, prehop2=False, ceiling=False, prehop3=False, prehop3h=False,
               pitearly=False)

    def at(a, y, x):
        return bool(a[y, x]) if 0 <= y < 13 and 0 <= x < 16 else False

    def near(a, y, x):
        return any(at(a, y, x + d) for d in (-1, 0, 1))

    def pit(s, x):
        return 0 <= x < 16 and not s[12, x] and not s[11, x]

    ys, xs = np.nonzero(M0)
    if len(ys):
        r = int(ys.max()); c = int(xs[ys.argmax()])           # lowest Mario cell now
        below = at(S, r + 1, c)
        ah = (not below) and (near(M1, r + 1, c) or near(M2, r + 1, c))
        out["wall"] = below and at(S, r, c + 1) and near(M1, r, c) and near(M2, r, c) and not near(M3, r + 1, c)
        out["wallhold"] = ah and (at(S, r, c + 1) or (at(S, r + 1, c + 1) and not at(S, r + 2, c)))
        if r in MR and c in MC:
            gj = below and near(M1, r, c) and not (near(M2, r + 1, c) or near(M3, r + 1, c))
            out["press"] = gj and (at(E, r, c + 1) or at(E, r, c + 2))
            cnt = lambda cols: sum(at(E, r + dr, c + dc) for dr in EROWS for dc in cols)
            out["holden"] = ah and (cnt(NEAR) + cnt(ZONE)) > 0
            if r in CEIL_ROWS and c in SC:
                out["ceiling"] = ah and at(S, r - 2, c - 1) and at(S, r - 2, c) and at(S, r - 2, c + 1)
                out["prehop3h"] = (ah and all(at(S, 7, c + d) for d in (0, 1, 2, 3))
                                   and not at(S, 7, c - 1) and not at(S, 7, c + 4))
            if r in LETGO_ROWS:
                wall10 = sum(at(S, 10, c + dc) for dc in range(1, 6))
                pits = sum(pit(S, c + d) for d in PIT_AHEAD)
                out["letgo"] = ah and (cnt(NEAR) + 2 * cnt((NEXT,)) - 3 * cnt(ZONE) - 3 * wall10 - 3 * pits - 2) > 0
            out["holdpit"] = ah and (sum(pit(S, c + d) for d in PIT_AHEAD) - pit(S, c + 5)) > 0 and not at(S, r + 1, c + 1)
            if r in LEDGE_ROWS and c in LEDGE_COLS:
                lone = sum(at(E, r + dr, c + dc) for dr in range(1, 5) for dc in (3, 4))
                close = sum(at(E, r + dr, c + dc) for dr in range(0, 5) for dc in (0, 1, 2))
                out["ledge"] = gj and lone > 0 and close == 0 and not at(S, r + 1, c + 1)
            if r == GROUND and c in SC:
                out["prehop"] = gj and all(pit(S, c + d) for d in (5, 6, 7))
                out["bounce"] = below and near(M1, r - 1, c) and near(M2, r - 1, c) and at(E, r, c + 1)
                out["prehop2"] = (gj and at(S, 7, c + 1) and at(S, 3, c + 4) and at(S, 3, c + 5) and at(S, 3, c + 6)
                                  and not at(S, 7, c) and not at(S, 7, c + 2))
                out["prehop3"] = (gj and all(at(S, 7, c + d) for d in (0, 1, 2, 3))
                                  and not at(S, 7, c - 1) and not at(S, 7, c + 4))
    ys, xs = np.nonzero(M3)
    if len(ys):
        r = int(ys.max()); c = int(xs[ys.argmax()])           # lowest Mario cell three decisions ago
        if r in PITPRESS_ROWS and c in MC:
            S3 = stack[0] == 1
            g3 = at(S3, r + 1, c) and near(M0, r, c) and near(M1, r, c)
            out["pitearly"] = g3 and pit(S3, c + 2) and not pit(S3, c + 4) and not pit(S3, c + 1)
    ys, xs = np.nonzero(M1)
    if len(ys):
        r = int(ys.max()); c = int(xs[ys.argmax()])           # lowest Mario cell one decision ago
        if r in PITPRESS_ROWS and c in MC:
            g1 = at(S1, r + 1, c) and near(M0, r, c) and not near(M2, r + 1, c) and not near(M3, r + 1, c)
            out["pitpress"] = g1 and pit(S1, c + 1)
    return out


def action(o):
    """the action that follows from the rules: any reason to press/hold, unless 'let go' overrules"""
    return any(v for k, v in o.items() if k not in ("letgo", "ceiling")) and not o["letgo"] and not o["ceiling"]


if __name__ == "__main__":
    n = build()
    n.save("work/try7.npz")
    print("conv1 channels", len(n.conv1_names), "maps", len(n.maps), "units", len(n.units))
    print({k: int((v != 0).sum()) for k, v in n.w.items()})
