"""The rules of the step-2 network as plain Python (to check the weights against; no game here)."""
import numpy as np

ROWS, COLS = 13, 16
MCOLS = range(0, 12)


def feet(m):
    rr, cc = np.nonzero(m == 3)
    best = None
    for r, c in zip(rr, cc):
        if r == ROWS - 1 or m[r + 1, c] != 3:
            best = (int(r), int(c))
    return best


def at(m, r, c, v):
    return int(0 <= r < ROWS and 0 <= c < COLS and m[r, c] == v)


def solid(m, r, c):
    return at(m, r, c, 1)


def enemy(m, r, c):
    return at(m, r, c, 2)


def rising(maps, r, c):
    m1, m2 = maps[1], maps[2]
    low2 = sum(at(m2, r + 1, c + d, 3) for d in (-1, 0, 1))
    same2 = sum(at(m2, r, c + d, 3) for d in (-1, 0, 1))
    low1 = sum(at(m1, r + 1, c + d, 3) for d in (-1, 0, 1))
    return max(low2, 0) + max(same2 + low1 - low2 - 1, 0)     # RA + RB (feet term = 1)


def no_ground(m, c):
    return int(0 <= c < COLS and m[11, c] != 1)


def decide(maps):
    ft = [feet(m) for m in maps]
    rows = [f[0] if f else None for f in ft]
    reasons = []
    if ft[3] is None:
        return 3, ""
    r, c = ft[3]
    m = maps[3]
    if c not in MCOLS:
        return 3, ""
    stable = rows[2] == r and rows[1] is not None and rows[1] <= r and rows[0] is not None and rows[0] <= r
    if r <= 10 and stable and solid(m, r + 1, c):
        ev = sum(solid(m, r, c + k) for k in (1, 2, 3))
        ev += sum(enemy(m, r, c + k) for k in (1, 2, 3, 4))
        ev += sum(enemy(m, r + j, c + k) for j in (1, 2, 3, 4) for k in range(1, 7))
        ev += no_ground(m, c + 1)
        if ev >= 1:
            reasons.append("ground")
    if r <= 10 and c >= 1 and stable and solid(m, r + 1, c - 1) and not solid(m, r + 1, c) \
            and not solid(m, 11, c):
        reasons.append("edge")
    if r <= 9 and rising(maps, r, c) >= 1:
        ev = sum(solid(m, r, c + k) for k in (1, 2, 3)) + solid(m, r + 1, c + 1)
        ev += no_ground(m, c + 1)
        ev += sum(enemy(m, rr, c + k) for rr in range(r, ROWS) for k in (3, 4, 5, 6, 7))
        if ev >= 1:
            reasons.append("hold")
    return (4 if reasons else 3), "+".join(reasons)
