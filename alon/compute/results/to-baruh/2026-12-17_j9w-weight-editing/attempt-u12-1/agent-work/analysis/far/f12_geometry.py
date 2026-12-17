"""Geometry model of a running jump at the far hazards (offline model, no game played). Same assumptions as
pairs/a21_geometry.py (checked there against 3 recorded passes), extended to the far level:
  * feet-row trajectory per hold length = median of recorded full-speed ground take-offs (pairs/a08_jump_traj.py),
    interpolated per frame (4 frames per decision); Mario's speed per decision from DX (list) or constant;
  * feet y = (row + 1) * 240/84, head = feet - 16, head probe at x + 8 (centre);
  * enemy contact when |Mario centre - enemy centre| < 12 px and Mario's feet are lower than the enemy top + 2 px:
    'STOMP' if Mario is moving down, otherwise 'HIT' (death);
  * Koopa: 24 px tall (top y 184), walks left 2.6 px/decision; Goomba: 16 px (top y 192), 2.4 px/decision;
  * blocks (from the far panorama, f04_layout.py), y 144-160 (mid) or 80-96 (high): BONK when rising with the head
    inside the block's height band under it; SIDE when running into its face; ON BLOCK when coming down on its top.
Cases: every recorded take-off at the Koopa (model check against the recorded outcome), and the counterfactual
take-offs of the 5 far F2 deaths (A released before the landing: jump AT the landing; or a release AT the landing:
jump one decision later), for holds 1-5 and a full hold.
Usage: python work/analysis/far/f12_geometry.py > work/analysis/far/out_f12_geometry.txt
"""
import numpy as np

TRAJ = {1: [72, 68, 61, 58, 59, 65, 72], 2: [72, 68, 61, 55, 53, 56, 62, 69, 72],
        3: [73, 68, 61, 55, 50, 49, 53, 60, 67, 73], 4: [72, 68, 61, 55, 50, 46, 47, 52, 59, 66, 73],
        5: [72, 68, 61, 55, 50, 46, 44, 46, 52, 59, 66, 72],
        8: [72, 68, 61, 55, 50, 46, 44, 43, 43, 47, 54, 61, 68, 72]}
SY = 240 / 84
BLOCKS = [(1600, 1632, 144, 160, "bricks1600"), (1696, 1712, 144, 160, "?1696"), (1744, 1760, 144, 160, "?1744"),
          (1744, 1760, 80, 96, "?1744high"), (1792, 1808, 144, 160, "?1792"), (1888, 1904, 144, 160, "brick1888"),
          (1936, 1984, 80, 96, "bricks1936high")]


def simulate(x0, hold, enemies, dx=None):
    """enemies: list of (name, centre x at the take-off decision, speed px/decision (negative = left), top y)."""
    tr = np.array(TRAJ[hold], float)
    n = len(tr) - 1
    frames = n * 4
    t = np.arange(frames + 1) / 4.0
    rows = np.interp(t, np.arange(n + 1), tr)
    if dx is None:
        dx = [12] * n
    dx = list(dx) + [dx[-1]] * max(0, n - len(dx))
    xs = np.concatenate([[x0], x0 + np.cumsum(np.repeat(np.asarray(dx[:n], float) / 4.0, 4))])
    feet = (rows + 1) * SY
    head = feet - 16
    vy = np.diff(feet, prepend=feet[0])
    for f in range(1, frames + 1):
        c = xs[f] + 8
        for (bx0, bx1, by0, by1, bn) in BLOCKS:
            if vy[f] < 0 and by0 <= head[f] < by1 and bx0 <= c < bx1:
                return f"BONK {bn}", f / 4, xs[f]
            if xs[f] + 13 > bx0 and xs[f] + 3 < bx1 and head[f] < by1 and feet[f] > by0 + 2 and vy[f] >= 0 \
                    and feet[f] - vy[f] <= by0 + 2:
                return f"ON {bn}", f / 4, xs[f]
            if xs[f] + 13 > bx0 and xs[f] + 3 < bx1 and head[f] < by1 and feet[f] > by0 + 2:
                return f"SIDE {bn}", f / 4, xs[f]
        for (name, e0, v, top) in enemies:
            g = e0 + v * f / 4.0
            if abs(c - g) < 12 and feet[f] > top - 2:
                if feet[f] >= 205:
                    return f"HIT {name} (ground)", f / 4, xs[f]
                if vy[f] > 0:
                    return f"STOMP {name}", f / 4, xs[f]
                return f"HIT {name} (rising)", f / 4, xs[f]
    behind = all(e0 + v * frames / 4.0 < xs[-1] + 8 - 12 for (_, e0, v, _) in enemies)
    return ("CLEAR" if behind else "LANDS BEFORE"), n, xs[-1]


def run(label, x0, enemies, dx, recorded=""):
    outs = []
    for hold in (1, 2, 3, 4, 5, 8):
        o, k, x = simulate(x0, hold, enemies, dx)
        outs.append(f"h{hold}: {o}" + (f"@k{k:.1f}" if o not in ("CLEAR",) else ""))
    d = ", ".join(f"{nm} {e0 - (x0 + 8):+.0f}" for nm, e0, v, top in enemies)
    print(f"{label:34s} x0 {x0:5d} ({d}) {('[' + recorded + ']') if recorded else ''}\n      " + " | ".join(outs))


K = lambda c: ("Koopa", c, -2.6, 184)   # noqa: E731
G = lambda c, nm="G": (nm, c, -2.4, 192)   # noqa: E731
print("=== model check: recorded take-offs at the Koopa (Koopa centre at the take-off decision from f10) ===")
run("c0 e2 s397 (RAB x3, RB)", 1610, [K(1698)], [12, 12, 12, 12, 12, 3, 1], "hold 3; passed over; side of ?1696 at s403")
run("c2 e24 s338 (LA, RAB...)", 1608, [K(1704)], [11, 11, 12, 12, 12, 12, 12, 11, 11, 12, 12], "hold >= 8; landed on ?1744")
run("c4 e3 s239 (RAB x3, RB)", 1624, [K(1700)], [10, 11, 12, 12, 12, 11, 11, 11], "hold 3; on ?1696 at s245")
run("c4 e10 s215 (RAB x2, RB)", 1626, [K(1700)], [10, 12, 12, 12, 11, 1], "hold 2 + re-press; STOMPED the Koopa ~s220")
run("c4 e18 s208 (RAB x4, RB)", 1619, [K(1704)], [8, 10, 12, 12, 12, 12, 9, 7], "hold 4; on ?1696 at s215")
print("\n=== counterfactual take-offs of the far F2 deaths ===")
print("(A) jump at the A-held landing itself (A released in the last falling decision)")
run("c4 e4 landing s198", 1615, [K(1702)], [11, 12, 12, 12, 12])
run("c2 e21 landing s218", 1619, [K(1685)], [8, 9, 12, 12, 12])
run("c4 e24 landing s342", 1643, [K(1695)], [12, 12, 12, 12, 12])
run("c0 e2 landing s412 (pair 1800)", 1727, [G(1822, "G1"), G(1846, "G2")], [9, 11, 12, 12, 12])
run("c2 e24 landing s364 (pair 1984)", 1912, [G(1983, "G1"), G(2005, "G2")], [8, 9, 12, 12, 12])
print("(B) release at the landing, jump one decision later (landing + 1)")
run("c4 e4 s199", 1626, [K(1699)], [12, 12, 12, 12, 12])
run("c2 e21 s219", 1627, [K(1682)], [9, 12, 12, 12, 12])
run("c4 e24 s343", 1655, [K(1694)], [12, 12, 12, 12, 12])
run("c0 e2 s413 (pair 1800)", 1736, [G(1819, "G1"), G(1840, "G2")], [11, 12, 12, 12, 12])
run("c2 e24 s365 (pair 1984)", 1920, [G(1976, "G1"), G(2000, "G2")], [9, 12, 12, 12, 12])
