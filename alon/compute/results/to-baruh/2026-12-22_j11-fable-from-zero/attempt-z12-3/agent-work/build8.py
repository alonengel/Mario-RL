"""Variant of step 5: no "keep A" towards any 4-high pipe (so no flight over the 3rd pipe either).  python work/build8.py work/try8.npz
Families of hidden units (all written by rule, see why3.md):
  A   take-off from the ground (wall / enemy / pit)          Q[4]
  B   last chance at the edge of a pit                        Q[4]
  LE  on a ledge with an enemy on lower ground ahead          Q[4]
  R   rising: keep A while there is a reason                  Q[4]
  RP  rising: keep A if a release would land in a pit         Q[4]
  PIPE on top of a 4-high pipe: walk to its middle, press down when the middle is crossed
  ROOM in the bonus room: come back from the top of the exit pipe
"""
import json
import sys

sys.path.insert(0, "work")
from netlib import Net, Expr, ROWS, COLS, group_row  # noqa: E402

K = 4096.0             # weight of a "must hold" condition; larger than any evidence sum
BIG = 4096.0           # output weight of the pipe / room units (beats every jump evidence)
MCOLS = range(0, 12)   # columns where Mario's feet can be in the level (0..11 seen)
PCOLS = range(4, 12)   # columns used by the families that only matter while the screen scrolls
QCOLS = range(6, 12)   # columns of the pipe families (Mario is at 7..9 there)
RCOLS = range(7, 10)
WCOLS = range(3, 12)   # the waiting rules on the 3-high pipe: his screen column drops when he steps back


def add_rising(n):
    n.new_c1("RA")      # feet here now, Mario one row lower in frame 2 (column within +-1)
    n.c1_tap("RA", 3, 3, 0, 0, 1.0)
    n.c1_tap("RA", 3, 3, 1, 0, -1.0)
    for dc in (-1, 0, 1):
        n.c1_tap("RA", 2, 3, 1, dc, 1.0)
    n.w["1.bias"][n.c1["RA"]] = -1.0
    n.new_c1("RB")      # feet here now, same row in frame 2, one row lower in frame 1
    n.c1_tap("RB", 3, 3, 0, 0, 1.0)
    n.c1_tap("RB", 3, 3, 1, 0, -1.0)
    for dc in (-1, 0, 1):
        n.c1_tap("RB", 2, 3, 0, dc, 1.0)
        n.c1_tap("RB", 1, 3, 1, dc, 1.0)
        n.c1_tap("RB", 2, 3, 1, dc, -1.0)
    n.w["1.bias"][n.c1["RB"]] = -2.0
    first = n.new_c3("PR", 4)
    for a in range(2):
        for b in range(2):
            for src in ("RA", "RB"):
                n.w["3.weight"][first + 2 * a + b, n.c1[src], a + 1, b + 1] = 1.0


def add_edge_tiles(n):
    """conv1 L2 / R2: in frame 2 Mario's feet stood on a solid whose left / right neighbour is empty."""
    for name, f, dc in (("L2", 2, -1), ("L1", 1, -1), ("L0", 0, -1)):
        n.new_c1(name)
        n.c1_tap(name, f, 3, 0, 0, 1.0)
        n.c1_tap(name, f, 3, 1, 0, -1.0)
        n.c1_tap(name, f, 1, 1, 0, 1.0)
        n.c1_tap(name, f, 1, 1, dc, -1.0)
        n.w["1.bias"][n.c1[name]] = -1.0
        n.row_group(name + "ROW", name)


def build():
    n = Net()
    add_rising(n)
    add_edge_tiles(n)
    S = lambda r, c: n.cell("S3", r, c)   # noqa: E731
    E = lambda r, c: n.cell("E3", r, c)   # noqa: E731
    P = lambda r, c: n.cell("P3", r, c)   # noqa: E731

    def stable(r):
        return n.feet_in_row(2, r) + n.feet_row_le(1, r) + n.feet_row_le(0, r)

    def no_ground(c):
        return (1.0 - S(11, c)) if 0 <= c < COLS else Expr()

    def unit(pos, neg, out, desc, extra=None):
        """ReLU(K*(sum(pos) - sum(neg) - len(pos)) + extra); extra defaults to 1."""
        z = Expr()
        for p in pos:
            z = z + p
        for q in neg:
            z = z - q
        z = K * (z - float(len(pos))) + (extra if extra is not None else 1.0)
        return n.add_unit(z, out, desc)

    room = S(1, 0)        # the left wall of the bonus room; row 1 is never solid in the level

    # ---- A: take-off -----------------------------------------------------------------------
    for r in range(0, 11):
        for c in (MCOLS if r == 10 else PCOLS):
            ev = Expr()
            for k in (1, 2, 3):
                ev = ev + 64.0 * E(r, c + k) + 4.0 * S(r, c + k)
            ev = ev + 64.0 * no_ground(c + 1)
            ev = ev + E(r, c + 4) - S(r - 3, c + 1) - S(r - 3, c + 2)   # early take-off unless a low ceiling
            neg = [room] if (r, c) == (10, 11) else []                   # room: walk into the exit pipe
            unit([P(r, c), S(r + 1, c), n.feet_in_row(2, r), n.feet_row_le(1, r), n.feet_row_le(0, r)],
                 neg, {4: 1.0}, {"fam": "A", "r": r, "c": c}, extra=ev)

    # ---- B: edge of a pit ------------------------------------------------------------------
    for r in range(5, 11):
        for c in PCOLS:
            neg = [S(r + 1, c)] + ([S(11, c)] if r + 1 != 11 else [])
            unit([P(r, c), S(r + 1, c - 1), n.feet_in_row(2, r), n.feet_row_le(1, r), n.feet_row_le(0, r)],
                 neg, {4: 400.0}, {"fam": "B", "r": r, "c": c})      # 400: the inhibition units cannot cancel it

    # ---- LE: on a ledge, enemy on lower ground ahead ------------------------------------------
    for r in range(4, 10):
        for c in PCOLS:
            ev = Expr()
            for j in (1, 2, 3, 4):
                for k in range(1, 7):
                    if r != 7:                                  # on the 3-high pipe Mario waits instead (family P2)
                        ev = ev + E(r + j, c + k)
            ev = ev + S(r - 1, c + 3) + S(r - 1, c + 4)        # a platform to jump onto (block row after the exit pipe)
            unit([P(r, c), S(r + 1, c), n.feet_in_row(2, r), n.feet_row_le(1, r), n.feet_row_le(0, r)],
                 [S(r + 1, c + 1)], {4: 1.0}, {"fam": "LE", "r": r, "c": c}, extra=ev)

    # ---- R: rising, keep A while there is a reason ---------------------------------------------
    for r in range(0, 10):
        for c in range(3, 12):          # column 3: the jump onto the platform of the bonus room
            ev = Expr()
            for k in (1, 2, 3, 4):
                ev = ev + S(r, c + k)
            ev = ev + S(r + 1, c + 1) + no_ground(c + 1)
            for rr in range(r, ROWS):
                for k in (3, 4, 5, 6, 7):
                    ev = ev + E(rr, c + k)
            unit([n.cell("PR", r, c)], [], {4: 1.0}, {"fam": "R", "r": r, "c": c}, extra=ev)
    for r in (7, 8, 9):                 # column 2, same rule: a jump at the room's platform that starts one cell early
        ev = S(r, 3) + S(r, 4) + S(r, 5) + S(r, 6) + S(r + 1, 3) + no_ground(3)
        for rr in range(r, ROWS):
            for k in (3, 4, 5, 6, 7):
                ev = ev + E(rr, 2 + k)
        unit([n.cell("PR", r, 2)], [], {4: 1.0}, {"fam": "R", "r": r, "c": 2}, extra=ev)

    # ---- RP: rising, a release now would land in a pit, and nothing to land on before it ------
    for r in range(7, 10):
        for c in PCOLS:
            ev = Expr()
            for k in (2, 3, 4, 5):
                ev = ev + no_ground(c + k)
            neg = [S(rr, c + k) for rr in range(r + 1, 11) for k in (1, 2)]
            unit([n.cell("PR", r, c)], neg, {4: 1.0}, {"fam": "RP", "r": r, "c": c}, extra=ev)

    # ---- PIPE: the 4-high pipe (feet row 6 when standing on it) ---------------------------------
    # S(10, c-7) / S(10, c-8): the 3-high pipe that stands 8 columns left of the 3rd pipe -> not the 4th pipe
    l2 = group_row(n, "L2ROW", 6)
    on_left = [group_row(n, "L0ROW", 6), group_row(n, "L1ROW", 6), l2]   # frames 0..2 stood on a left-edge tile
    for c in QCOLS:
        left_pos = [S(7, c), S(8, c), S(7, c + 1)]
        left_neg = [S(7, c - 1), S(10, c - 1), S(10, c - 7)]
        right_pos = [S(7, c), S(8, c), S(7, c - 1)]
        right_neg = [S(7, c + 1), S(10, c + 1), S(10, c - 2), S(10, c - 8)]
        fresh = 3.0 - on_left[0] - on_left[1] - on_left[2]      # >= 1 unless he stood on the left tile for 3 frames
        unit([P(6, c)] + left_pos, left_neg, {10: 2 * BIG},
             {"fam": "PIPE", "kind": "left tile, not standing yet: down", "c": c}, extra=fresh)
        unit([P(6, c)] + left_pos + on_left, left_neg, {2: BIG},
             {"fam": "PIPE", "kind": "left tile, standing: small hop to the right", "c": c})
        unit([P(6, c)] + right_pos + [l2], right_neg, {10: 2 * BIG},
             {"fam": "PIPE", "kind": "came from left tile: down", "c": c})
        for rr in (4, 5):   # in the air above the pipe: no button but down -> keeps his drift, lands with down held
            unit([P(rr, c)] + left_pos, left_neg, {10: BIG}, {"fam": "PIPE", "kind": "above left tile: down", "c": c})
        landed = 3.0 - n.feet_in_row(0, 6) - n.feet_in_row(1, 6) - n.feet_in_row(2, 6)   # >= 1: came down just now
        unit([P(6, c)] + right_pos, right_neg, {10: 2 * BIG},
             {"fam": "PIPE", "kind": "right tile, just landed: down", "c": c}, extra=landed)
        if c >= 8:      # only where the 3-high pipe would be visible
            unit([P(6, c)] + right_pos, right_neg, {6: BIG},
                 {"fam": "PIPE", "kind": "right tile of the 4th pipe: walk left", "c": c})
        for rr in (4, 5):
            unit([P(rr, c)] + right_pos, right_neg, {6: BIG} if c >= 8 else {10: BIG},
                 {"fam": "PIPE", "kind": "above right tile: brake (4th pipe) or no button", "c": c})

    # ---- P2: the 3-high pipe (feet row 7 on it) and the Goomba that walks between it and the next pipe.
    #      Mario waits on its right tile and walks off only when the Goomba is at the far end. ---------
    l2_7 = group_row(n, "L2ROW", 7)
    on_left7 = [group_row(n, "L0ROW", 7), group_row(n, "L1ROW", 7), l2_7]
    for c in WCOLS:
        lpos = [S(8, c), S(10, c), S(8, c + 1)]
        lneg = [S(8, c - 1), S(10, c - 1)]
        rpos = [S(8, c), S(10, c), S(8, c - 1)]
        rneg = [S(8, c + 1), S(10, c + 1)]
        seen_l = Expr()
        for k in range(2, 8):
            seen_l = seen_l + E(10, c + k)                     # Goomba anywhere in the 6 cells behind the pipe
        near_r = Expr()
        for k in range(1, 6):
            near_r = near_r + E(10, c + k)                     # Goomba in the first 5 of them
        unit([P(7, c)] + lpos, lneg, {0: BIG}, {"fam": "P2", "kind": "left tile: stand", "c": c}, extra=seen_l)
        unit([P(7, c)] + lpos + on_left7, lneg, {1: 2 * BIG}, {"fam": "P2", "kind": "left tile, standing: walk right", "c": c},
             extra=seen_l)
        unit([P(7, c)] + rpos, rneg, {0: BIG}, {"fam": "P2", "kind": "right tile, Goomba not at the far end: stand", "c": c},
             extra=near_r)
        unit([P(7, c)] + rpos + [l2_7], rneg, {6: 2 * BIG}, {"fam": "P2", "kind": "right tile, came from left tile: brake", "c": c},
             extra=near_r)
        unit([P(7, c)] + rpos, rneg + [n.feet_in_row(2, 7)], {6: 2 * BIG},
             {"fam": "P2", "kind": "right tile, just landed: brake", "c": c}, extra=near_r)
        unit([P(7, c)] + rpos, rneg + [E(10, c + k) for k in range(1, 6)], {1: BIG},
             {"fam": "P2", "kind": "right tile, Goomba at the far end: walk off", "c": c}, extra=E(10, c + 6))
        for rr in (5, 6):   # in the air above it with a Goomba behind the pipe: land on it, slowly
            unit([P(rr, c)] + lpos, lneg + [S(7, c)], {0: BIG}, {"fam": "P2", "kind": "above left tile: no button", "c": c},
                 extra=seen_l)
            unit([P(rr, c)] + rpos, rneg + [S(7, c)], {6: BIG}, {"fam": "P2", "kind": "above right tile: brake", "c": c},
                 extra=near_r + E(10, c + 6))

    # ---- INH3 / RINH: never fly over the 3-high pipe or the 4th pipe: on the ground no early take-off
    #      (INH3; also not for the Goomba seen behind the pipe), in the air no "keep A" while the pipe's
    #      left column is still 2-4 cells away (a random jump then ends in front of the pipe). ----------
    for c in range(5, 12):
        for k in (2, 3):
            neg = [S(7, c + k), S(10, c + 1)] + ([S(10, c + k - 1)] if k != 2 else [])
            unit([P(10, c), S(8, c + k), S(10, c + k)], neg, {4: -300.0}, {"fam": "INH3", "c": c, "k": k})
    for r in (8, 9):
        for c in RCOLS:
            for k in ((2, 3, 4) if r == 9 else (2, 3)):
                unit([P(r, c), S(8, c + k), S(10, c + k)], [S(7, c + k), S(10, c + k - 1)], {4: -300.0},
                     {"fam": "RINH3", "r": r, "c": c, "k": k})
                unit([P(r, c), S(7, c + k), S(10, c + k)], [S(10, c + k - 1)], {4: -300.0},
                     {"fam": "RINH4", "r": r, "c": c, "k": k})

    # ---- INH: on the ground, a 4-high pipe 2 or 3 columns ahead that is the 4th pipe: do not jump early,
    #      run into it and jump from a standstill (that lands on its left tile at walking speed) -------
    for c in range(5, 12):
        for k in (2, 3):
            neg = [S(10, c + 1), S(10, c + k - 7)] + ([S(10, c + k - 1)] if k != 2 else [])   # c+k = its left column
            unit([P(10, c), S(7, c + k), S(10, c + k)], neg, {4: -12.0},
                 {"fam": "INH", "c": c, "k": k})

    # ---- ROOM: bonus room, on or above the exit pipe: go back left -----------------------------
    for r in range(7, 9):
        for c in (12, 13, 14):
            unit([P(r, c), room], [], {6: BIG}, {"fam": "ROOM", "r": r, "c": c})

    n.w["8.bias"][3] = 0.5      # default action: right + B
    return n


if __name__ == "__main__":
    net = build()
    net.save(sys.argv[1])
    json.dump(net.units, open(sys.argv[1].replace(".npz", "_units.json"), "w"))
    fam = {}
    for u in net.units:
        fam[u["fam"]] = fam.get(u["fam"], 0) + 1
    print("conv1 channels", len(net.c1), "conv3 channels", sum(k for _, k in net.c3.values()),
          "hidden units", len(net.units), fam)
