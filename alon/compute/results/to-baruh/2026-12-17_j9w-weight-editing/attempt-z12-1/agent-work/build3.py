"""Step 2 network: short hops by default, A is held in the air only for a reason. No fitting.

Classes: 0 empty, 1 solid, 2 enemy, 3 Mario.  One-hot channel = 4*frame + class, frame 3 = newest.
X_f[dr, dc] = class X in frame f at offset (dr, dc) from the cell (dr = +1 is the row below).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EMP, SOL, ENE, MAR = 0, 1, 2, 3
ROWS, COLS = 13, 16
GROUND = 11  # the row of the ground surface; a column with row 11 empty is a pit

# conv1 channels
C_SAME, C_RISE, C_AIR, C_FALL, C_BLK, C_SOL, C_ENE, C_EMP, C_EDGE = range(9)
# conv3 channels: one pooled, then groups of 4 (one channel per row/col parity = full resolution)
D_BLK = 0
D_SAME, D_INAIR, D_FALL, D_SOL, D_ENE, D_EMP, D_EDGE = 4, 8, 12, 16, 20, 24, 28

A_RIGHT_B, A_RIGHT_A_B, A_LEFT = 3, 4, 6
WAIT_ROWS = range(0, 9)  # standing rows of ledges at least 2 cells above the ground


def ch(frame, cls):
    return 4 * frame + cls


def feat(group, r, c):
    """Index in the 3584 flattened conv3 features of full-resolution cell (r, c) of a parity-split group."""
    return (group + 2 * (r % 2) + (c % 2)) * 56 + (r // 2) * 8 + (c // 2)


def build(opt=None):
    o = dict(K=8.0, landpress=True, pit2=True, e_zone=(5, 6, 7), blocked=True, wait=True, wait_zone=(2, 3, 4, 5))
    o.update(opt or {})
    with np.load(ROOT / "base.npz") as z:
        w = {k: z[k].copy() for k in z.files}
    W1, b1, W3 = w["1.weight"], w["1.bias"], w["3.weight"]
    W6, b6, W8, b8 = w["6.weight"], w["6.bias"], w["8.weight"], w["8.bias"]

    def put1(k, frame, cls, dr, dc, v):
        W1[k, ch(frame, cls), dr + 1, dc + 1] += v

    def feet(k):  # Mario's lowest cell is here (newest map)
        put1(k, 3, MAR, 0, 0, 1)
        put1(k, 3, MAR, 1, 0, -1)

    def prev_row(k, dr, v):  # Mario one decision ago in row r+dr, cols c-1..c+1
        for dc in (-1, 0, 1):
            put1(k, 2, MAR, dr, dc, v)

    # SAME: feet here, one decision ago in this row (not lower)
    feet(C_SAME); prev_row(C_SAME, 0, 1); prev_row(C_SAME, 1, -1); b1[C_SAME] = -1
    # RISE: feet here, one decision ago one row lower
    feet(C_RISE); prev_row(C_RISE, 1, 1); b1[C_RISE] = -1
    # AIR: SAME and nothing solid below or below-left (in the air near the top, not standing, not walking off a ledge)
    feet(C_AIR); prev_row(C_AIR, 0, 1); prev_row(C_AIR, 1, -1)
    put1(C_AIR, 3, SOL, 1, 0, -1); put1(C_AIR, 3, SOL, 1, -1, -1); b1[C_AIR] = -1
    # FALL: feet here, one decision ago neither in this row nor the row below (he came down)
    feet(C_FALL); prev_row(C_FALL, 0, -1); prev_row(C_FALL, 1, -1)
    # BLK: Mario in this cell in all 4 maps and solid to his right in all 4 maps
    for f in range(4):
        put1(C_BLK, f, MAR, 0, 0, 1)
        put1(C_BLK, f, SOL, 0, 1, 1)
    b1[C_BLK] = -7
    # EDGE: stands here (SAME, solid below) and the cell below-right is empty: last column of a ledge
    feet(C_EDGE); prev_row(C_EDGE, 0, 1); prev_row(C_EDGE, 1, -1)
    put1(C_EDGE, 3, SOL, 1, 0, 1); put1(C_EDGE, 3, EMP, 1, 1, 1); b1[C_EDGE] = -3
    put1(C_SOL, 3, SOL, 0, 0, 1)
    put1(C_ENE, 3, ENE, 0, 0, 1)
    put1(C_EMP, 3, EMP, 0, 0, 1)

    # --- conv3 ---------------------------------------------------------------------------------
    W3[D_BLK, C_BLK, 1:3, 1:3] = 1
    for d, ks in ((D_SAME, (C_SAME,)), (D_INAIR, (C_RISE, C_AIR)), (D_FALL, (C_FALL,)),
                  (D_SOL, (C_SOL,)), (D_ENE, (C_ENE,)), (D_EMP, (C_EMP,)), (D_EDGE, (C_EDGE,))):
        for pi in (0, 1):
            for pj in (0, 1):
                for k in ks:
                    W3[d + 2 * pi + pj, k, 1 + pi, 1 + pj] = 1

    # --- Linear 6 ------------------------------------------------------------------------------
    K = o["K"]
    units = {"jumpA": []}
    n = 0

    def add(terms, bias, name):
        nonlocal n
        for idx, v in terms:
            W6[n, idx] += v
        b6[n] = bias
        units.setdefault(name, []).append(n)
        n += 1
        return n - 1

    def inside(r, c):
        return 0 <= r < ROWS and 0 <= c < COLS

    W6[n, D_BLK * 56:(D_BLK + 1) * 56] = 1
    units["blk"] = [n]
    n += 1

    mario_rows = range(0, 11)
    for c in range(COLS):
        same_col = [(feat(D_SAME, r, c), K) for r in mario_rows]
        air_col = [(feat(D_INAIR, r, c), K) for r in mario_rows]
        # pit1: Mario (same row as before) in column c; pit in this column or the next
        t = same_col + [(feat(D_EMP, GROUND, cc), 1) for cc in (c, c + 1) if cc < COLS]
        add(t, -K, "pit1")
        # pit2: pit starts 2 columns ahead and is at most 2 wide (ground again at c+4): jump one cell early too
        if o["pit2"] and c + 4 < COLS:
            add(same_col + [(feat(D_EMP, GROUND, c + 2), 1), (feat(D_SOL, GROUND, c + 4), 1)], -K - 1, "pit2")
        # holdpit: rising / near the top, pit under him or within 2 columns ahead: keep A
        t = air_col + [(feat(D_EMP, GROUND, cc), 1) for cc in (c, c + 1, c + 2) if cc < COLS]
        add(t, -K, "holdpit")
        # waitL: stands on the last column of a high ledge and an enemy on the ground is where he would drop: step back
        if o["wait"]:
            t = [(feat(D_EDGE, r, c), K) for r in WAIT_ROWS]
            t += [(feat(D_ENE, GROUND - 1, c + d), 1) for d in o["wait_zone"] if c + d < COLS]
            add(t, -K, "waitL")

    for r in mario_rows:
        for c in range(0, 14):
            # J: stands at (r, c) and wall 1-2 ahead or enemy 1-3 ahead in his row -> press A
            t = [(feat(D_SAME, r, c), K), (feat(D_SOL, r + 1, c), K)]
            t += [(feat(D_SOL, r, c + d), 1) for d in (1, 2) if inside(r, c + d)]
            t += [(feat(D_ENE, r, c + d), 1) for d in (1, 2, 3) if inside(r, c + d)]
            add(t, -2 * K, "J")
        for c in range(0, 13):
            if r > 9:
                break
            # H: rising / near the top at (r, c): keep A if a wall is beside or just below-ahead,
            #    or an enemy below sits where a released hop would land (5-7 columns ahead)
            t = [(feat(D_INAIR, r, c), K)]
            t += [(feat(D_SOL, rr, c + d), 1) for rr in (r, r + 1) for d in (1, 2) if inside(rr, c + d)]
            t += [(feat(D_ENE, rr, c + d), 1) for rr in range(r + 1, 11) for d in o["e_zone"] if inside(rr, c + d)]
            add(t, -K, "H")
            # L: just came down onto solid at (r, c) and an enemy is 1-2 ahead: press A at once
    if o["landpress"]:
        r = GROUND - 1
        for c in range(0, 14):
            t = [(feat(D_FALL, r, c), K), (feat(D_SOL, r + 1, c), K)]
            t += [(feat(D_ENE, r, c + d), 1) for d in (1, 2) if inside(r, c + d)]
            add(t, -2 * K, "L")

    # --- Linear 8 ------------------------------------------------------------------------------
    b8[A_RIGHT_B] = 1.0
    for name in ("pit1", "pit2", "holdpit", "J", "H", "L"):
        for u in units.get(name, []):
            W8[A_RIGHT_A_B, u] = 10.0
    if o["blocked"]:
        W8[A_LEFT, units["blk"][0]] = 500.0
    for u in units.get("waitL", []):
        W8[A_LEFT, u] = 500.0
    assert n <= 512, n
    assert all(v.dtype == np.float32 for v in w.values())
    return w, units, n


if __name__ == "__main__":
    out = sys.argv[1]
    w, units, n = build()
    np.savez(out, **w)
    print("saved", out, "hidden units used:", n, {k: len(v) for k, v in units.items()})
