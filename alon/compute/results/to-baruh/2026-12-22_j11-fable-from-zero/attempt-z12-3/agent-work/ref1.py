"""The rules of the step-1 network written as plain Python, to check the weights against (no game here)."""
import numpy as np

ROWS, COLS = 13, 16


def feet(m):
    """(row, col) of Mario's feet in one map, or None."""
    rr, cc = np.nonzero(m == 3)
    best = None
    for r, c in zip(rr, cc):
        if r == ROWS - 1 or m[r + 1, c] != 3:
            best = (int(r), int(c))
    return best


def solid(m, r, c):
    return 0 <= r < ROWS and 0 <= c < COLS and m[r, c] == 1


def enemy(m, r, c):
    return 0 <= r < ROWS and 0 <= c < COLS and m[r, c] == 2


def decide(maps):
    """maps (4, 13, 16) -> (action, reason)."""
    ft = [feet(m) for m in maps]
    rows = [f[0] if f else 0 for f in ft]
    reasons = []
    if rows[1] + 2 * rows[2] - 3 * rows[3] > 0:
        reasons.append("rise")
    if ft[3] is not None and all(f is not None for f in ft):
        r, c = ft[3]
        m = maps[3]
        stable = rows[2] == r and rows[1] <= r and rows[0] <= r
        if r <= 10 and stable and solid(m, r + 1, c):
            near = sum(solid(m, r, c + k) + enemy(m, r, c + k) + enemy(m, r + 1, c + k) for k in (1, 2, 3))
            if c + 1 < COLS and not solid(m, 11, c + 1):
                near += 1
            far = enemy(m, r, c + 4)
            ceil = solid(m, r - 3, c + 1) + solid(m, r - 3, c + 2)
            if 4 * near + far - ceil >= 1:
                reasons.append("ground")
        if r <= 10 and c >= 1 and stable and solid(m, r + 1, c - 1) and not solid(m, r + 1, c) \
                and not solid(m, 11, c):
            reasons.append("edge")
    return (4 if reasons else 3), "+".join(reasons)
