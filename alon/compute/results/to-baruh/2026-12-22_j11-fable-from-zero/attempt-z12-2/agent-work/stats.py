"""Statistics of a scoring call, to understand the game (nothing is fitted).

    python work/stats.py CALL
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def mario_cell(p):
    rc = np.argwhere(p == 3)
    if len(rc) == 0:
        return None
    r, c = rc[rc[:, 0].argmax()]           # feet = lowest Mario cell
    return int(r), int(c), len(rc)


def main():
    call = int(sys.argv[1])
    folder = ROOT / "log" / "calls" / f"{call:03d}"
    res = json.loads((folder / "result.json").read_text())
    t = np.load(folder / "trace.npz")
    ep, step, x, act, rnd, pic = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["picture"]

    rows_ground, cols, enemy_rows, speeds = Counter(), Counter(), Counter(), Counter()
    jumps = []                              # (episode, step, x at take-off, decisions in the air, dx, rows risen, big)
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e)
        air_start = None
        prev = None
        for k, j in enumerate(m):
            mc = mario_cell(pic[j])
            if mc is None:
                prev = None
                continue
            r, c, n = mc
            cols[c] += 1
            grounded = r + 1 < 13 and pic[j][r + 1, c] == 1
            if grounded:
                rows_ground[r] += 1
            for er, ec in np.argwhere(pic[j] == 2):
                enemy_rows[int(er)] += 1
            if k > 0:
                speeds[int(x[j] - x[m[k - 1]])] += 1
            if not grounded and air_start is None:
                air_start = (k, r, r)
            elif not grounded:
                air_start = (air_start[0], air_start[1], min(air_start[2], r))
            elif air_start is not None:
                k0, r0, rmin = air_start
                j0 = m[max(k0 - 1, 0)]
                jumps.append((int(e), int(step[j0]), int(x[j0]), k - k0 + 1, int(x[j] - x[j0]), r0 + 1 - rmin, n))
                air_start = None
    print("Mario feet row when standing:", sorted(rows_ground.items()))
    print("Mario column:", sorted(cols.items()))
    print("enemy rows:", sorted(enemy_rows.items()))
    print("x change per decision:", sorted(speeds.items()))
    d = Counter((a, b) for _, _, _, a, b, _, _ in jumps)
    print("jumps (decisions in air, dx) -> count; top 40:")
    for (a, b), n in sorted(d.items(), key=lambda kv: -kv[1])[:40]:
        print(f"   air {a:2d} dx {b:4d}  x{n}")
    ends = Counter()
    for r in res["episodes"]:
        m = ep == r["episode"]
        ends[(r["end"], int(x[m][-1]) // 50 * 50)] += 1
    print("ends (kind, last x rounded down to 50):", sorted(ends.items(), key=lambda kv: kv[0][1]))


if __name__ == "__main__":
    main()
