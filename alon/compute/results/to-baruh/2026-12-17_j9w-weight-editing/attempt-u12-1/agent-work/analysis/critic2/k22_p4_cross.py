"""Pipe-4 crossings -> landing -> pit 1, per call (as lateleft/ll05 for calls 0-3, extended to call 4).
For each game that gets past x 950: the recorded Left decisions at x 898-990, the first ground landing at x >= 950
(x, dx, A held before), the first jump start after the landing (x), and whether pit 1 was passed (max x >= 1140).
Usage: python work/analysis/critic2/k22_p4_cross.py [CALL ...]"""
import sys

import numpy as np

from k00_lib import full_rows, SH, HL, HA

calls = [int(a) for a in sys.argv[1:]] or [0, 1, 2, 3, 4]
pool = []
for call in calls:
    res, tr, z = full_rows(call)
    print(f"\n===== call {call}")
    for ep in range(30):
        mx = res["episodes"][ep]["max_x"]
        if mx < 950:
            continue
        m = np.flatnonzero(tr["episode"] == ep)
        x = tr["x_before"][m]
        lefts = [k for k in range(len(m)) if 898 <= x[k] < 990 and HL[tr["action"][m[k]]]]
        land = next((k for k in range(len(m)) if x[k] >= 950 and z["on_ground"][m[k]]), None)
        if land is None:
            continue
        js = next((k for k in range(land, len(m)) if z["jump_start"][m[k]] and x[k] < 1104), None)
        passed = mx >= 1140
        pool.append((call, ep, x[land], z["a_held_prev"][m[land]], len(lefts), passed))
        print(f"  e{ep:2d}: Left at 898-990: {len(lefts)} ({' '.join(f'{x[k]}:{SH[tr["action"][m[k]]]}' for k in lefts)}); "
              f"landing x {x[land]} dx {z['dx'][m[land]]:.0f} Aheld {z['a_held_prev'][m[land]]}; next jump start "
              f"{x[js] if js is not None else '-'}; pit 1 {'passed' if passed else 'DIED'} (max x {mx})")
print("\npooled (calls given): landing x band -> crossings / with Left / pit-1 passed")
for lo, hi in ((944, 970), (970, 986), (986, 1000), (1000, 1100)):
    s = [p for p in pool if lo <= p[2] < hi]
    print(f"   {lo}-{hi}: {len(s)} crossings, with Left {sum(p[4] > 0 for p in s)}, A held at landing "
          f"{sum(p[3] == 1 for p in s)}, passed pit 1 {sum(p[5] for p in s)}")
