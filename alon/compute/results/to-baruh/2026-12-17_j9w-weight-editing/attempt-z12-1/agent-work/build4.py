"""Step 3 network. Hand-set weights only (0, +-1, K, 10, 500); no fitting.

Classes: 0 empty, 1 solid, 2 enemy, 3 Mario.  One-hot channel = 4*frame + class, frame 3 = newest.
X_f[dr, dc] = class X in frame f at offset (dr, dc) from the cell (dr = +1 is the row below).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EMP, SOL, ENE, MAR = 0, 1, 2, 3
ROWS, COLS = 13, 16
GROUND = 11          # row of the ground surface; a column with row 11 empty is a pit
FLOOR = GROUND - 1   # row of Mario's cell when he stands on the ground

# conv1 channels (detectors centred on Mario's lowest cell, and copies of the newest map)
C_STAND, C_RISE, C_AIR, C_LAND, C_EDGE, C_BLK, C_SOL, C_ENE, C_EMP = range(9)
# conv3 channels: BLK summed over the map; the others at full resolution (4 channels = row/col parity)
D_BLK = 0
D_STAND, D_RISE, D_AIR, D_LAND, D_EDGE, D_SOL, D_ENE, D_EMP = range(4, 36, 4)

A_NOOP, A_RIGHT_B, A_RIGHT_A_B, A_LEFT = 0, 3, 4, 6


def ch(frame, cls):
    return 4 * frame + cls


def feat(group, r, c):
    """Index in the 3584 flattened conv3 features of full-resolution cell (r, c) of a parity-split group."""
    return (group + 2 * (r % 2) + (c % 2)) * 56 + (r // 2) * 8 + (c // 2)


DEFAULT = dict(
    K=8.0,
    wall_dx=(1, 2),          # take-off: solid in his row this many cells ahead
    enemy_dx=(1, 2, 3),      # take-off: enemy in his row this many cells ahead
    hold_wall_dx=(1, 2, 3),  # in the air: keep A while solid in his row / the row below, this many cells ahead
    hold_enemy_dx=(5, 6, 7), # in the air: keep A while an enemy below is where a released hop would land
    first_rise_hold=True,    # the first decision after a take-off from the ground always keeps A (hop >= 2 decisions)
    land_enemy_dx=(1, 2),    # landing decision: press at once if an enemy is this close
    land_pit=True,           # landing decision: press at once if the next column is a pit
    pit2=True,               # ground level: also jump one cell early if the pit is at most 2 wide
    hold_pit_zone=(2, 3, 4), # rising: keep A while a pit starts where a released hop would come down ...
    hold_pit_guard=(1, 2, 3),  # ... unless a block stands on the ground in these columns ahead (stairs before the pit)
    wait=True, wait_zone=(2, 3, 4, 5), wait_rows=range(0, 9),
    wait_n=True, wait_n_rows=(6, 7, 8),
    blocked=True,
    j_cols=range(1, 13), h_cols=range(1, 12), n_cols=range(2, 12),
)


def build(opt=None):
    o = dict(DEFAULT)
    o.update(opt or {})
    with np.load(ROOT / "base.npz") as z:
        w = {k: z[k].copy() for k in z.files}
    W1, b1, W3 = w["1.weight"], w["1.bias"], w["3.weight"]
    W6, b6, W8, b8 = w["6.weight"], w["6.bias"], w["8.weight"], w["8.bias"]

    def put1(k, frame, cls, dr, dc, v):
        W1[k, ch(frame, cls), dr + 1, dc + 1] += v

    def feet(k):  # Mario's lowest cell is here (newest map): +1 here, -1 if Mario is also in the cell below
        put1(k, 3, MAR, 0, 0, 1)
        put1(k, 3, MAR, 1, 0, -1)

    def prev_row(k, dr, v):  # Mario one decision ago in row r+dr, cols c-1..c+1
        for dc in (-1, 0, 1):
            put1(k, 2, MAR, dr, dc, v)

    def same_row(k):  # one decision ago in this row and not one lower (big Mario fills two rows)
        prev_row(k, 0, 1)
        prev_row(k, 1, -1)

    # STAND: feet here, same row as one decision ago, solid below            (3 conditions -> bias -2)
    feet(C_STAND); same_row(C_STAND); put1(C_STAND, 3, SOL, 1, 0, 1); b1[C_STAND] = -2
    # RISE: feet here, one decision ago one row lower
    feet(C_RISE); prev_row(C_RISE, 1, 1); b1[C_RISE] = -1
    # AIR: feet here, same row, nothing solid below or below-left (near the top of a jump)
    feet(C_AIR); same_row(C_AIR); put1(C_AIR, 3, SOL, 1, 0, -1); put1(C_AIR, 3, SOL, 1, -1, -1); b1[C_AIR] = -1
    # LAND: feet here, solid below, one decision ago neither in this row nor the row below (he came down)
    feet(C_LAND); prev_row(C_LAND, 0, -1); prev_row(C_LAND, 1, -1); put1(C_LAND, 3, SOL, 1, 0, 1); b1[C_LAND] = -1
    # EDGE: STAND and the cell below-right is empty (last column of a ledge)
    feet(C_EDGE); same_row(C_EDGE); put1(C_EDGE, 3, SOL, 1, 0, 1); put1(C_EDGE, 3, EMP, 1, 1, 1); b1[C_EDGE] = -3
    # BLK: Mario in this cell in all 4 maps and solid to his right in all 4 maps
    for f in range(4):
        put1(C_BLK, f, MAR, 0, 0, 1)
        put1(C_BLK, f, SOL, 0, 1, 1)
    b1[C_BLK] = -7
    put1(C_SOL, 3, SOL, 0, 0, 1)
    put1(C_ENE, 3, ENE, 0, 0, 1)
    put1(C_EMP, 3, EMP, 0, 0, 1)

    # --- conv3 ---------------------------------------------------------------------------------
    W3[D_BLK, C_BLK, 1:3, 1:3] = 1
    for d, k in ((D_STAND, C_STAND), (D_RISE, C_RISE), (D_AIR, C_AIR), (D_LAND, C_LAND), (D_EDGE, C_EDGE),
                 (D_SOL, C_SOL), (D_ENE, C_ENE), (D_EMP, C_EMP)):
        for pi in (0, 1):
            for pj in (0, 1):
                W3[d + 2 * pi + pj, k, 1 + pi, 1 + pj] = 1

    # --- Linear 6 ------------------------------------------------------------------------------
    K = o["K"]
    units = {}
    n = 0

    def inside(r, c):
        return 0 <= r < ROWS and 0 <= c < COLS

    def add(name, gate, reasons, extra_bias=0.0):
        """ReLU(K*(sum of gate features - len(gate)) + sum of reasons + extra_bias): 0 unless every gate is 1."""
        nonlocal n
        for (g, r, c) in gate:
            W6[n, feat(g, r, c)] += K
        for (g, r, c, v) in reasons:
            if inside(r, c):
                W6[n, feat(g, r, c)] += v
        b6[n] = -K * len(gate) + extra_bias
        units.setdefault(name, []).append(n)
        n += 1

    def add_col(name, group, rows, c, reasons, extra_bias=0.0):
        """Gate = Mario feature `group` anywhere in column c (at most one cell is 1)."""
        nonlocal n
        for r in rows:
            W6[n, feat(group, r, c)] += K
        for (g, r, cc, v) in reasons:
            if inside(r, cc):
                W6[n, feat(g, r, cc)] += v
        b6[n] = -K + extra_bias
        units.setdefault(name, []).append(n)
        n += 1

    W6[n, D_BLK * 56:(D_BLK + 1) * 56] = 1
    units["blk"] = [n]
    n += 1

    stand_rows = range(0, FLOOR + 1)
    for c in range(COLS):
        # pit in the next column: jump (from the ground or from a stair top)
        add_col("pit1", D_STAND, stand_rows, c, [(D_EMP, GROUND, c + 1, 1)])
        # ground level, pit 2 ahead and at most 2 wide (ground again at c+4): jump one cell early as well
        if o["pit2"] and c + 4 < COLS:
            add_col("pit2", D_STAND, [FLOOR], c, [(D_EMP, GROUND, c + 2, 1), (D_SOL, GROUND, c + 4, 1)], -1)
        # landing decision with the pit in the next column: press at once
        if o["land_pit"]:
            add_col("landpit", D_LAND, stand_rows, c, [(D_EMP, GROUND, c + 1, 1)])
        # landing decision on the ground with an enemy close ahead: press at once
        if o["land_enemy_dx"]:
            add_col("landene", D_LAND, [FLOOR], c, [(D_ENE, FLOOR, c + d, 1) for d in o["land_enemy_dx"]])
        # rising, and a released hop would come down in a pit (flat ground in between): keep A, fly over it
        if o["hold_pit_zone"]:
            add_col("HP", D_RISE, range(0, FLOOR), c,
                    [(D_EMP, GROUND, c + d, 1) for d in o["hold_pit_zone"]]
                    + [(D_SOL, FLOOR, c + d, -K) for d in o["hold_pit_guard"]])
        # last column of a high ledge and an enemy on the ground where he would drop: step back
        if o["wait"]:
            add_col("waitL", D_EDGE, o["wait_rows"], c, [(D_ENE, FLOOR, c + d, 1) for d in o["wait_zone"]])

    for r in stand_rows:
        for c in o["j_cols"]:
            # J: stands at (r, c); wall or enemy ahead in his row -> press A
            reasons = [(D_SOL, r, c + d, 1) for d in o["wall_dx"]] + [(D_ENE, r, c + d, 1) for d in o["enemy_dx"]]
            add("J", [(D_STAND, r, c)], reasons)
    for r in range(0, FLOOR):
        for c in o["h_cols"]:
            wall = [(D_SOL, rr, c + d, 1) for rr in (r, r + 1) for d in o["hold_wall_dx"]]
            enemy = [(D_ENE, rr, c + d, 1) for rr in range(r + 1, FLOOR + 1) for d in o["hold_enemy_dx"]]
            pit = [(D_EMP, GROUND, c, 1), (D_EMP, GROUND, c + 1, 1)]
            # HR: rising at (r, c): keep A for a wall, a pit, an enemy in the landing zone,
            #     and always on the first decision after leaving the ground (ground two rows below)
            extra = []
            if r == FLOOR - 1:
                extra.append((D_EMP, GROUND, c + 2, 1))
                if o["first_rise_hold"]:
                    extra.append((D_SOL, GROUND, c, 1))
            if r == FLOOR - 2:
                extra.append((D_EMP, GROUND, c + 2, 1))
            add("HR", [(D_RISE, r, c)], wall + enemy + pit + extra)
            # HA: same row in the air at (r, c): the same reasons, but not when a surface is 2 rows below
            #     (he is about to land: A must be up before the landing)
            add("HA", [(D_AIR, r, c)], wall + enemy + pit + [(D_SOL, r + 2, c, -K)])
    if o["wait_n"]:
        for r in o["wait_n_rows"]:
            for c in o["n_cols"]:
                # one column before the last column of a high ledge, enemy in the drop zone: stand still
                add("waitN", [(D_STAND, r, c), (D_SOL, r + 1, c + 1), (D_EMP, r + 1, c + 2)],
                    [(D_ENE, FLOOR, c + 1 + d, 1) for d in o["wait_zone"]])

    # --- Linear 8 ------------------------------------------------------------------------------
    b8[A_RIGHT_B] = 1.0
    for name in ("pit1", "pit2", "landpit", "landene", "HP", "J", "HR", "HA"):
        for u in units.get(name, []):
            W8[A_RIGHT_A_B, u] = 10.0
    for name in ("waitL",) + (("blk",) if o["blocked"] else ()):
        for u in units.get(name, []):
            W8[A_LEFT, u] = 500.0
    for u in units.get("waitN", []):
        W8[A_NOOP, u] = 500.0
    assert n <= 512, n
    assert all(v.dtype == np.float32 for v in w.values())
    return w, units, n


if __name__ == "__main__":
    out = sys.argv[1]
    w, units, n = build()
    np.savez(out, **w)
    print("saved", out, "hidden units used:", n, {k: len(v) for k, v in units.items()})
