"""The rules of the step-3 network -> candidate for step 5 (build7.py) as plain Python (to check the weights against; no game here)."""
import numpy as np

ROWS, COLS = 13, 16
MCOLS = range(0, 12)
PCOLS = range(4, 12)
QCOLS = range(6, 12)
RCOLS = range(7, 10)
WCOLS = range(3, 12)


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
    return max(low2, 0) + max(same2 + low1 - low2 - 1, 0)


def no_ground(m, c):
    return int(0 <= c < COLS and m[11, c] != 1)


def edge_tile(m2, row, dc):
    """frame 2: feet in `row`, standing on a solid whose neighbour (dc = -1 left, +1 right) is empty."""
    f = feet(m2)
    return int(f is not None and f[0] == row and solid(m2, row + 1, f[1]) and not solid(m2, row + 1, f[1] + dc))


def decide(maps):
    """-> (action, reasons)."""
    ft = [feet(m) for m in maps]
    rows = [f[0] if f else None for f in ft]
    if ft[3] is None:
        return 3, ""
    r, c = ft[3]
    m = maps[3]
    room = solid(m, 1, 0)
    why = []
    # pipe / room units (they beat everything else)
    if r in (4, 5, 6) and c in QCOLS and solid(m, 7, c) and solid(m, 8, c):          # 4-high pipe
        left = solid(m, 7, c + 1) and not solid(m, 7, c - 1) and not solid(m, 10, c - 1) and not solid(m, 10, c - 7)
        right = solid(m, 7, c - 1) and not solid(m, 7, c + 1) and not solid(m, 10, c + 1) \
            and not solid(m, 10, c - 2) and not solid(m, 10, c - 8)
        if r in (4, 5):
            if left:
                return 10, "pipe-air-down"
            if right:
                return (6, "pipe-air-brake") if c >= 8 else (10, "pipe-air-down")
        else:
            stand = all(edge_tile(maps[f], 6, -1) for f in (0, 1, 2))
            landed = not all(x == 6 for x in rows[:3])
            if (left and not stand) or (right and (edge_tile(maps[2], 6, -1) or landed)):
                return 10, "pipe-down"
            if right and c >= 8:
                return 6, "pipe-left"
            if left and stand:
                return 2, "pipe-hop"
    if r in (5, 6, 7) and c in WCOLS and solid(m, 8, c) and solid(m, 10, c):          # 3-high pipe
        left = solid(m, 8, c + 1) and not solid(m, 8, c - 1) and not solid(m, 10, c - 1)
        right = solid(m, 8, c - 1) and not solid(m, 8, c + 1) and not solid(m, 10, c + 1)
        seen_l = sum(enemy(m, 10, c + k) for k in range(2, 8))
        near_r = sum(enemy(m, 10, c + k) for k in range(1, 6))
        far_r = enemy(m, 10, c + 6)
        if r in (5, 6):
            if left and not solid(m, 7, c) and seen_l >= 1:
                return 0, "p2-air-coast"
            if right and not solid(m, 7, c) and near_r + far_r >= 1:
                return 6, "p2-air-brake"
        else:
            q = {0: 0, 1: 0, 6: 0}
            if left:
                q[0] += seen_l
                if all(edge_tile(maps[f], 7, -1) for f in (0, 1, 2)):
                    q[1] += 2 * seen_l
            if right:
                q[0] += near_r
                if edge_tile(maps[2], 7, -1):
                    q[6] += 2 * near_r
                if rows[2] != 7:
                    q[6] += 2 * near_r
                if near_r == 0:
                    q[1] += far_r
            best = max(q.values())
            if best > 0:
                a = min(k for k, v in q.items() if v == best)
                return a, {0: "p2-stand", 1: "p2-walk-right", 6: "p2-brake"}[a]
    if room and 7 <= r <= 8 and c in (12, 13, 14):
        return 6, "room-left"
    stable = rows[2] == r and rows[1] is not None and rows[1] <= r and rows[0] is not None and rows[0] <= r
    ground = r <= 10 and stable and solid(m, r + 1, c)
    rinh = False
    if r in (8, 9) and c in RCOLS:
        for k in ((2, 3, 4) if r == 9 else (2, 3)):
            if solid(m, 8, c + k) and solid(m, 10, c + k) and not solid(m, 7, c + k) and not solid(m, 10, c + k - 1):
                rinh = True
            if solid(m, 7, c + k) and solid(m, 10, c + k) and not solid(m, 10, c + k - 1) and not solid(m, 10, c + k - 7):
                rinh = True
    inh = 0
    if r == 10 and 5 <= c <= 11:
        for k in (2, 3):
            if solid(m, 7, c + k) and solid(m, 10, c + k) and not solid(m, 10, c + 1) and not solid(m, 10, c + k - 7) \
                    and not solid(m, 10, c + k - 1):
                inh += 12
    if r == 10 and 5 <= c <= 11:
        for k in (2, 3):
            if solid(m, 8, c + k) and solid(m, 10, c + k) and not solid(m, 7, c + k) and not solid(m, 10, c + 1) \
                    and not solid(m, 10, c + k - 1):
                inh += 300
    if ground and c in (MCOLS if r == 10 else PCOLS) and not (room and (r, c) == (10, 11)) and not rinh:
        ev = sum(64 * enemy(m, r, c + k) + 4 * solid(m, r, c + k) for k in (1, 2, 3))
        ev += 64 * no_ground(m, c + 1)
        ev += enemy(m, r, c + 4) - solid(m, r - 3, c + 1) - solid(m, r - 3, c + 2)
        if ev - inh >= 1:
            why.append("ground")
    if 5 <= r <= 10 and c in PCOLS and stable and solid(m, r + 1, c - 1) and not solid(m, r + 1, c) and not solid(m, 11, c):
        why.append("edge")
    if ground and 4 <= r <= 9 and c in PCOLS and not solid(m, r + 1, c + 1) and not rinh:
        if (0 if r == 7 else sum(enemy(m, r + j, c + k) for j in (1, 2, 3, 4) for k in range(1, 7))) \
                + solid(m, r - 1, c + 3) + solid(m, r - 1, c + 4) >= 1:
            why.append("ledge")
    if r <= 9 and (3 <= c <= 11 or (c == 2 and r >= 7)) and rising(maps, r, c) >= 1 and not rinh:
        ev = sum(solid(m, r, c + k) for k in (1, 2, 3, 4)) + solid(m, r + 1, c + 1) + no_ground(m, c + 1)
        ev += sum(enemy(m, rr, c + k) for rr in range(r, ROWS) for k in (3, 4, 5, 6, 7))
        if ev >= 1:
            why.append("hold")
    if 7 <= r <= 9 and c in PCOLS and rising(maps, r, c) >= 1 and not rinh:
        if sum(no_ground(m, c + k) for k in (2, 3, 4, 5)) >= 1 and \
                not any(solid(m, rr, c + k) for rr in range(r + 1, 11) for k in (1, 2)):
            why.append("hold-pit")
    return (4 if why else 3), "+".join(why)
