"""Geometry model (a21_geometry.simulate) applied to the candidate's recorded window take-offs, with the measured dc1,
for three air behaviours after the take-off: full speed (A or R+A+B held), Left braking like c2 e21 (dx 12, 9, 8, 7, ...),
and hold 1 (release at k1).
Usage: python work/analysis/pairs/a27_window_cases.py"""
from a21_geometry import simulate

CASES = [("c2 e10 s238", 1504, 34), ("c2 e26 s227", 1498, 41), ("c3 e6 s172", 1503, 35), ("c3 e23 s243", 1498, 38),
         ("c2 e6 s214", 1506, 30), ("c2 e21 s201", 1498, 36), ("c3 e6 s171", 1491, 50), ("c2 e11 s386", 1510, 24)]
BRAKE = [12, 9, 8, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7]
for name, x0, dc in CASES:
    out = []
    for label, hold, dx in (("full speed, hold 3", 3, None), ("full speed, hold 8", 8, None), ("hold 1", 1, None),
                            ("L+A braking, hold 3", 3, BRAKE)):
        o, k, x, ev = simulate(x0, hold, dx=dx, dc0=dc)
        out.append(f"{label}: {o}")
    print(f"{name} (x0 {x0}, dc1 {dc}): " + " | ".join(out))
