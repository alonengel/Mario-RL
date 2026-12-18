"""Hand-designed weights for the Mario grid network. No fitting: every number is set by a rule.

Classes in the map: 0 empty, 1 solid, 2 enemy, 3 Mario.  One-hot channel = 4*frame + class,
frame 3 = newest map, frame 2 = the map one decision earlier.

Notation: X_f[dr, dc] = class X in frame f at offset (dr, dc) from the cell (dr = +1 is the row below).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EMP, SOL, ENE, MAR = 0, 1, 2, 3
ROWS, COLS = 13, 16

# conv1 channels
C_SAME, C_RISE, C_AIR, C_BLK, C_SOL, C_ENE, C_EMP = range(7)
# conv3 channels
D_RISE, D_AIR, D_BLK = 0, 1, 2
D_SAME, D_SOL, D_ENE, D_EMP = 4, 8, 12, 16  # 4 channels each: one per (row parity, col parity)

A_RIGHT_B, A_RIGHT_A_B, A_LEFT = 3, 4, 6


def ch(frame, cls):
    return 4 * frame + cls


def feat(group, r, c):
    """Index, in the 3584 flattened conv3 features, of full-resolution cell (r, c) of a parity-split group."""
    return (group + 2 * (r % 2) + (c % 2)) * 56 + (r // 2) * 8 + (c // 2)


def build(opt=None):
    o = dict(K=8.0, w_s1=1.0, w_s2=1.0, w_e1=1.0, w_e2=1.0, w_e3=1.0, w_pit=1.0, late=True, blocked=True)
    o.update(opt or {})
    with np.load(ROOT / "base.npz") as z:
        w = {k: z[k].copy() for k in z.files}
    W1, b1, W3, b3 = w["1.weight"], w["1.bias"], w["3.weight"], w["3.bias"]
    W6, b6, W8, b8 = w["6.weight"], w["6.bias"], w["8.weight"], w["8.bias"]

    def put1(k, frame, cls, dr, dc, v):
        W1[k, ch(frame, cls), dr + 1, dc + 1] += v

    # --- conv1: detectors centred on Mario's feet cell (r, c) ----------------------------------
    def feet_same_row(k):
        # Mario's lowest cell here now, and one decision ago he was in this row (cols c-1..c+1), not lower
        put1(k, 3, MAR, 0, 0, 1)
        put1(k, 3, MAR, 1, 0, -1)
        for dc in (-1, 0, 1):
            put1(k, 2, MAR, 0, dc, 1)
            put1(k, 2, MAR, 1, dc, -1)

    # SAME: feet here, same row as one decision ago
    feet_same_row(C_SAME)
    b1[C_SAME] = -1
    # RISE: feet here, one decision ago he was one row lower
    put1(C_RISE, 3, MAR, 0, 0, 1)
    put1(C_RISE, 3, MAR, 1, 0, -1)
    for dc in (-1, 0, 1):
        put1(C_RISE, 2, MAR, 1, dc, 1)
    b1[C_RISE] = -1
    # AIR: SAME and nothing solid below or below-left (in the air near the top of a jump, not walking off a ledge)
    feet_same_row(C_AIR)
    put1(C_AIR, 3, SOL, 1, 0, -1)
    put1(C_AIR, 3, SOL, 1, -1, -1)
    b1[C_AIR] = -1
    # BLK: Mario in this cell in all 4 maps and solid to his right in all 4 maps
    for f in range(4):
        put1(C_BLK, f, MAR, 0, 0, 1)
        put1(C_BLK, f, SOL, 0, 1, 1)
    b1[C_BLK] = -7
    # copies of the newest map
    put1(C_SOL, 3, SOL, 0, 0, 1)
    put1(C_ENE, 3, ENE, 0, 0, 1)
    put1(C_EMP, 3, EMP, 0, 0, 1)

    # --- conv3: sum over 2x2 blocks (position-free) or one channel per parity (keeps every cell) ---
    for d, k in ((D_RISE, C_RISE), (D_AIR, C_AIR), (D_BLK, C_BLK)):
        W3[d, k, 1:3, 1:3] = 1
    for d, k in ((D_SAME, C_SAME), (D_SOL, C_SOL), (D_ENE, C_ENE), (D_EMP, C_EMP)):
        for pi in (0, 1):
            for pj in (0, 1):
                W3[d + 2 * pi + pj, k, 1 + pi, 1 + pj] = 1

    # --- Linear 6 -------------------------------------------------------------------------------
    K = o["K"]
    units = {}
    n = 0
    for name, d in (("rise", D_RISE), ("air", D_AIR), ("blk", D_BLK)):
        W6[n, d * 56:(d + 1) * 56] = 1
        units[name] = n
        n += 1
    # late(c): Mario (same row as before) in column c, and column c has no ground in row 11: over a pit
    units["late"] = []
    if o["late"]:
        for c in range(COLS):
            for r in range(0, 11):
                W6[n, feat(D_SAME, r, c)] = K
            W6[n, feat(D_EMP, 11, c)] = 1
            b6[n] = -K
            units["late"].append(n)
            n += 1
    # jump(r, c): Mario stands at (r, c) [same row as before, solid below] and something is ahead
    units["jump"] = []
    for r in range(0, 11):
        for c in range(0, COLS - 1):
            W6[n, feat(D_SAME, r, c)] = K
            W6[n, feat(D_SOL, r + 1, c)] = K
            b6[n] = -2 * K
            W6[n, feat(D_SOL, r, c + 1)] += o["w_s1"]
            W6[n, feat(D_ENE, r, c + 1)] += o["w_e1"]
            W6[n, feat(D_EMP, 11, c + 1)] += o["w_pit"]
            if c + 2 < COLS:
                W6[n, feat(D_SOL, r, c + 2)] += o["w_s2"]
                W6[n, feat(D_ENE, r, c + 2)] += o["w_e2"]
            if c + 3 < COLS:
                W6[n, feat(D_ENE, r, c + 3)] += o["w_e3"]
            units["jump"].append(n)
            n += 1

    # --- Linear 8 -------------------------------------------------------------------------------
    b8[A_RIGHT_B] = 1.0
    for u in [units["rise"], units["air"], *units["late"], *units["jump"]]:
        W8[A_RIGHT_A_B, u] = 10.0
    if o["blocked"]:
        W8[A_LEFT, units["blk"]] = 100.0
    assert all(v.dtype == np.float32 for v in w.values())
    return w, units, n


if __name__ == "__main__":
    out = sys.argv[1]
    w, units, n = build()
    np.savez(out, **w)
    print("saved", out, "hidden units used:", n)
