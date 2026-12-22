"""Builds the hand-designed network.  Every weight is placed by a rule written here; nothing is fitted.

Usage:  python work/build.py OUT.npz [version]

Design (v1)
-----------
conv `1`  : detectors anchored on Mario's feet cell in the newest map (3x3 neighbourhood)
conv `3`  : pools each 2x2 block (kernel entries [1..2][1..2] -> every cell is read exactly once),
            clips counts to booleans (pairs of channels with bias 0 / -1), keeps the column parity where needed
Linear 6  : a few logic units (AND / AND-NOT) on the pooled detectors
Linear 8  : Q[1] (right) = 0.5 constant, Q[2] (right + A) = sum of the "press A" units, everything else -10
            Q[3] / Q[4] = the same two with B, preferred only next to a pit (run-up: a running jump is longer)
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def ch(frame, cls):
    return 4 * frame + cls


EMPTY, SOLID, ENEMY, MARIO = 0, 1, 2, 3
S3, E3, M3 = ch(3, SOLID), ch(3, ENEMY), ch(3, MARIO)
M2, M1, M0 = ch(2, MARIO), ch(1, MARIO), ch(0, MARIO)


def feat(c, r, col):
    return c * 56 + r * 8 + col


def build(version="v1"):
    base = dict(np.load(ROOT / "base.npz"))
    w = {k: np.zeros_like(v) for k, v in base.items()}
    W1, b1 = w["1.weight"], w["1.bias"]
    W3, b3 = w["3.weight"], w["3.bias"]
    W6, b6 = w["6.weight"], w["6.bias"]
    W8, b8 = w["8.weight"], w["8.bias"]

    # ---------------- conv 1: kernel entry [i, j] reads cell (y + i - 1, x + j - 1) ----------------
    FEET, OKG, RISE, TNEAR, TLEDGE, TE2, SOL = range(7)

    # FEET: Mario's lowest cell (1 cell when small, the lower of 2 when big)
    W1[FEET, M3, 1, 1] = 1
    W1[FEET, M3, 2, 1] = -1

    # OKG: Mario stands (solid directly below) and a press of A now is a *fresh* press.
    #   s1, s2, s3 = Mario was in this same row (column +-1) one, two, three decisions ago.
    #   fire iff  s1 and (not s2 or s3):  2*s1 - s2 + s3 >= 2
    #   -> not on the decision of landing (s1 = 0), yes one decision later, and if that press did not start a jump
    #      (A was still held from the air) the next decision (1,1,0) releases A once, then it presses again (1,1,1).
    W1[OKG, M3, 1, 1] = 2
    W1[OKG, S3, 2, 1] = 2
    W1[OKG, M2, 1, :] = 2
    W1[OKG, M1, 1, :] = -1
    W1[OKG, M0, 1, :] = 1
    b1[OKG] = -5

    # RISE: Mario is in the air (no solid directly below) and in one of the 3 older maps he was one row lower
    #   -> he is still going up: keep A held (value = number of older maps that agree, 1..3)
    W1[RISE, M3, 1, 1] = 4
    for m in (M2, M1, M0):
        W1[RISE, m, 2, :] = 1
    W1[RISE, S3, 2, 1] = -4
    W1[RISE, M3, 2, 1] = -4
    b1[RISE] = -4

    # TNEAR: the cell right of Mario's feet is solid (pipe, stair) or an enemy
    W1[TNEAR, M3, 1, 1] = 1
    W1[TNEAR, S3, 1, 2] = 1
    W1[TNEAR, E3, 1, 2] = 1
    W1[TNEAR, M3, 2, 1] = -1
    b1[TNEAR] = -1

    # TLEDGE: the cell below-right of Mario's feet is not solid (pit or end of a platform)
    W1[TLEDGE, M3, 1, 1] = 1
    W1[TLEDGE, S3, 2, 2] = -1
    W1[TLEDGE, M3, 2, 1] = -1

    # TE2: an enemy two cells right of Mario's feet, same row (this unit sits on the cell between them)
    W1[TE2, M3, 1, 0] = 1
    W1[TE2, E3, 1, 2] = 1
    W1[TE2, M3, 2, 0] = -1
    b1[TE2] = -1

    # SOL: copy of "solid" (used for the bottom row = where the pits are)
    W1[SOL, S3, 1, 1] = 1

    # ---------------- conv 3: output cell (r, c) pools input cells (2r..2r+1, 2c..2c+1) ----------------
    A_OKA, A_OKB, A_T, A_REA, A_REB, A_ROA, A_ROB, A_SE, A_SO, A_FE, A_FO = range(11)
    W3[A_FE, FEET, 1:3, 1] = 1          # Mario's feet in an even column
    W3[A_FO, FEET, 1:3, 2] = 1          # ... in an odd column
    W3[A_OKA, OKG, 1:3, 1:3] = 1
    W3[A_OKB, OKG, 1:3, 1:3] = 1
    b3[A_OKB] = -1                      # A_OKA - A_OKB = min(OKG, 1)
    for t in (TNEAR, TLEDGE, TE2):
        W3[A_T, t, 1:3, 1:3] = 1
    W3[A_REA, RISE, 1:3, 1] = 1         # Mario in an even column
    W3[A_REB, RISE, 1:3, 1] = 1
    b3[A_REB] = -1
    W3[A_ROA, RISE, 1:3, 2] = 1         # Mario in an odd column
    W3[A_ROB, RISE, 1:3, 2] = 1
    b3[A_ROB] = -1
    W3[A_SE, SOL, 1, 1] = 1             # solid at (2r, 2c)
    W3[A_SO, SOL, 1, 2] = 1             # solid at (2r, 2c + 1)

    # ---------------- Linear 6 ----------------
    # H_JUMP = (press is fresh and Mario stands) AND (at least one trigger)
    H_JUMP = 0
    for r in range(7):
        for c in range(8):
            W6[H_JUMP, feat(A_OKA, r, c)] = 4
            W6[H_JUMP, feat(A_OKB, r, c)] = -4
            W6[H_JUMP, feat(A_T, r, c)] = 1
    b6[H_JUMP] = -4

    def solid_bottom(col):              # feature index of "solid in the bottom row (12) at column col"
        return feat(A_SE if col % 2 == 0 else A_SO, 6, col // 2)

    press_units = [H_JUMP]
    PIT_MAX_COL = 13                    # columns right of this are never read as a pit
    for c in range(16):                 # c = Mario's column
        u1, u2 = 1 + 2 * c, 2 + 2 * c
        ra, rb = (A_REA, A_REB) if c % 2 == 0 else (A_ROA, A_ROB)
        for r in range(7):
            W6[u1, feat(ra, r, c // 2)] = 3
            W6[u1, feat(rb, r, c // 2)] = -3
            W6[u2, feat(ra, r, c // 2)] = 6
            W6[u2, feat(rb, r, c // 2)] = -6
        # U1 = rising AND NOT (a pit starts where a full jump would come down):
        #      3*R + P3 - 2*P4 - 2*P5 - 1 > 0,   P_k = no solid in the bottom row at column c + k
        bias = -1.0
        for k, coef in ((3, 1.0), (4, -2.0), (5, -2.0)):
            if c + k <= PIT_MAX_COL:
                bias += coef            # P = 1 - S
                W6[u1, solid_bottom(c + k)] = -coef
        b6[u1] = bias
        # U2 = rising AND a pit under or just ahead of Mario (columns c-2 .. c+2): then the jump must be long
        bias = -6.0
        for k in range(-2, 3):
            if 0 <= c + k <= PIT_MAX_COL:
                bias += 1.0
                W6[u2, solid_bottom(c + k)] = -1.0
        b6[u2] = bias
        press_units += [u1, u2]

    # V[c] = Mario in column c AND a pit starts 1 or 2 columns ahead -> hold B (run-up, and jump with B)
    run_units = []
    for c in range(16):
        v = 40 + c
        fa = A_FE if c % 2 == 0 else A_FO
        for r in range(7):
            W6[v, feat(fa, r, c // 2)] = 4
        bias = -4.0
        for k in (1, 2):
            if c + k <= PIT_MAX_COL:
                bias += 1.0
                W6[v, solid_bottom(c + k)] = -1.0
        b6[v] = bias
        run_units.append(v)

    # ---------------- Linear 8 ----------------
    b8[:] = -10.0
    b8[1] = 0.5                         # right
    b8[2] = 0.0                         # right + A
    for u in press_units:
        W8[2, u] = 1.0
        W8[4, u] = 1.0
    b8[3] = 0.4                         # right + B: below "right" unless a pit is near (+0.5 per pit column)
    b8[4] = -0.1                        # right + A + B: same relation to "right + A"
    for v in run_units:
        W8[3, v] = 0.5
        W8[4, v] = 0.5
    return {k: v.astype(np.float32) for k, v in w.items()}


if __name__ == "__main__":
    out = sys.argv[1]
    version = sys.argv[2] if len(sys.argv) > 2 else "v1"
    np.savez(out, **build(version))
    print("wrote", out, version)
