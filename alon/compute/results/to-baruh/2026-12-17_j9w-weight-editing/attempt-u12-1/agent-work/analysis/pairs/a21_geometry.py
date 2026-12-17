"""Geometry of a running jump over the post-pit-2 Goomba pair (offline model, no game played).

Inputs, all measured from the recorded data (see the report):
  * feet-row trajectory per hold length: median of the recorded full-speed ground take-offs (a08_jump_traj.py);
    interpolated per frame (4 frames per decision); Mario moves 12 px per decision (3 px per frame) unless DX is given.
  * pair position: first Goomba centre distance at the take-off decision dc1 = 38 - 1.21 * (x0 - 1498) (all 12 recorded
    ground arrivals at full speed; +-4 px), second Goomba 23 px behind the first; both walk left 2.5 px per decision.
  * level: mid-height brick x [1504, 1520), y [144, 160) (rows 51-56); ground top y 208; Goomba 16 px tall (top y 192).
Model assumptions (stated, checked against the 3 recorded passes below):
  * Mario's feet y = (row + 1) * 240/84; head = feet - 16; head-collision probe at x + 8 (centre).
  * contact with a Goomba when |Mario centre - Goomba centre| < 12 px and Mario's feet are below the Goomba top + 2 px:
    'stomp' if Mario is moving down at that frame, otherwise 'HIT' (death); on the ground -> 'HIT'.
  * 'BONK' = head probe under the brick while rising with the head above y 160 (the rise stops; the outcome after a bonk
    is not modelled: in c2 e24 the fall after the bonk landed on both Goombas (two stomps) and Mario survived).
  * 'CLEAR' = both Goombas passed behind Mario without contact before the landing.
Usage: python work/analysis/pairs/a21_geometry.py"""
import numpy as np

TRAJ = {  # median feet row at decisions k = 0.. after the take-off decision (a08_jump_traj.py)
    1: [72, 68, 61, 58, 59, 65, 72],
    2: [72, 68, 61, 55, 53, 56, 62, 69, 72],
    3: [73, 68, 61, 55, 50, 49, 53, 60, 67, 73],
    4: [72, 68, 61, 55, 50, 46, 47, 52, 59, 66, 73],
    5: [72, 68, 61, 55, 50, 46, 44, 46, 52, 59, 66, 72],
    8: [72, 68, 61, 55, 50, 46, 44, 43, 43, 47, 54, 61, 68, 72],
}
SY = 240 / 84


def simulate(x0, hold, dx=None, dc0=None):
    tr = np.array(TRAJ[hold], float)
    n = len(tr) - 1
    frames = n * 4
    t = np.arange(frames + 1) / 4.0
    rows = np.interp(t, np.arange(n + 1), tr)
    if dx is None:
        xs = x0 + 3.0 * np.arange(frames + 1)
    else:  # per-decision dx list
        xs = np.concatenate([[x0], x0 + np.cumsum(np.repeat(np.asarray(dx, float) / 4.0, 4))])[: frames + 1]
    dc1 = (38 - 1.21 * (x0 - 1498)) if dc0 is None else dc0
    g1 = x0 + 8 + dc1 - 0.625 * np.arange(frames + 1)
    g2 = g1 + 23
    feet = (rows + 1) * SY
    head = feet - 16
    vy = np.diff(feet, prepend=feet[0])
    events = []
    for f in range(1, frames + 1):
        c = xs[f] + 8
        rising = vy[f] < 0
        if rising and 144 <= head[f] < 160 and 1504 <= c < 1520:
            return "BONK", f / 4, xs[f], events
        if xs[f] + 13 > 1504 and xs[f] + 3 < 1520 and head[f] < 160 and feet[f] > 146:
            return "SIDE(brick)", f / 4, xs[f], events
        if xs[f] + 13 > 1504 and xs[f] + 3 < 1520 and vy[f] > 0 and 140 <= feet[f] <= 146:
            return "ON BRICK", f / 4, xs[f], events
        for name, g in (("G1", g1[f]), ("G2", g2[f])):
            if abs(c - g) < 12 and feet[f] > 192 + 2 - 4:  # feet lower than the Goomba top (+2 px tolerance)
                if feet[f] >= 205:
                    return f"HIT {name} (ground)", f / 4, xs[f], events
                if vy[f] > 0:
                    events.append(f"stomp {name} k{f / 4:.2f}")
                    return "STOMP " + name, f / 4, xs[f], events
                return f"HIT {name} (rising)", f / 4, xs[f], events
    behind = (g2[-1] < xs[-1] + 8 - 12)
    return ("CLEAR" if behind else "LANDS BEFORE/AT G2"), n, xs[-1], events


if __name__ == "__main__":
    print("take-off x0 (full speed 12 px/dec) | dc1 | outcome for hold 1 / 2 / 3 / 4 / 5 / full(8)")
    for x0 in range(1430, 1525, 4):
        dc1 = 38 - 1.21 * (x0 - 1498)
        outs = []
        for hold in (1, 2, 3, 4, 5, 8):
            o, k, x, ev = simulate(x0, hold)
            outs.append(f"{o}@k{k:.1f}" if o != "CLEAR" else "CLEAR")
        print(f"  x0 {x0:4d} dc1 {dc1:5.1f} | " + " | ".join(outs))
    print("\nchecks against the recorded passes:")
    o = simulate(1471, 1)
    print(f"  c2 e24: take-off 1471, hold 1 (RAB then RB)        -> {o[0]} at k {o[1]:.2f}, x {o[2]:.0f}   (recorded: coin out of the brick at s329, x 1495-1507)")
    o = simulate(1498, 3, dx=[12, 9, 8, 7, 7, 7, 7, 7, 7, 7])
    print(f"  c2 e21: take-off 1498, L+A x3 (dx 12,9,8,7..)       -> {o[0]} (recorded: passed over both, landed ~1569)")
    o = simulate(1499, 3, dx=[12, 11, 9, 9, 8, 9, 8, 9, 8, 8])
    print(f"  c0 e2 : take-off 1499, RAB*,LA,LA (dx 12,11,9,9,..) -> {o[0]} (recorded: passed over both, landed ~1574-1582)")
