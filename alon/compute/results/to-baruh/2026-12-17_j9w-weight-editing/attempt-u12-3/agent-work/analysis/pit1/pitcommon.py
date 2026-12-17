"""Shared loader for the pit analysis (calls 000 / 001): trace, region rows, locator output, phase labels, exact hidden.

Phase labels (region rows only; level x 880-1260, ground feet row 72, no elevated support in x 944-1230):
  G = feet 71..73 (feet at ground level; a take-off picture is still G, the next one shows the rise)
  U / D / A = airborne with feet rising / falling / unchanged (vs the previous picture, threshold 0.5 row)
  P = feet >= 76 (below the ground surface: falling into the pit)
A state: has_A(a) for a in (2 R+A, 4 R+A+B, 5 A, 7 L+A, 9 L+A+B). A press = has_A(a_k) and not has_A(a_{k-1}).
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from common import NAMES, load_trace, load_weights, stack_index, run_forward  # noqa: E402,F401

HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
SHORT = {"noop": "NO", "R": "R", "R+A": "RA", "R+B": "RB", "R+A+B": "RAB", "A": "A", "L": "L", "L+A": "LA",
         "L+B": "LB", "L+A+B": "LAB", "down": "DN", "up": "UP"}
PIT_LO, PIT_HI = 1104, 1135


def load_call(call):
    t, res = load_trace(call)
    z = np.load(HERE / "loc_pit.npz")
    rows = z[f"c{call}_rows"]
    loc = {k: z[f"c{call}_{k}"] for k in ("S", "m", "y", "top", "conf")}
    ep = t["episode"]
    n = len(ep)
    y = np.full(n, np.nan)
    top = np.full(n, np.nan)
    m = np.full(n, np.nan)
    y[rows] = loc["y"]
    top[rows] = loc["top"]
    m[rows] = loc["m"]
    phase = np.full(n, "-", dtype="<U1")
    for i in rows:
        if i - 1 >= 0 and ep[i - 1] == ep[i] and not np.isnan(y[i - 1]):
            dy1 = y[i] - y[i - 1]
        else:
            dy1 = 0
        if y[i] >= 76:
            phase[i] = "P"          # below the ground surface: in the pit
        elif 71 <= y[i] <= 73 or (68.5 <= y[i] < 71 and abs(dy1) <= 2):
            # feet at ground level (sprite changes can move the top row; feet are reliable). Feet read 1-3 rows high in
            # front of the hill at x ~1030-1075 (cf. jump-phase caveat), hence the tolerance when the feet are static.
            phase[i] = "G"
        elif dy1 < -0.5:
            phase[i] = "U"
        elif dy1 > 0.5:
            phase[i] = "D"
        else:
            phase[i] = "A"          # airborne, feet unchanged (apex)
    act = t["action"]
    prevA = np.zeros(n, bool)
    prevA[1:] = HAS_A[act[:-1]] & (ep[1:] == ep[:-1])
    dx = np.zeros(n, int)
    same = ep[1:] == ep[:-1]
    dx[:-1] = np.where(same, t["x_before"][1:] - t["x_before"][:-1], 0)
    return dict(t=t, res=res, rows=rows, y=y, top=top, m=m, phase=phase, prevA=prevA, dx=dx, ep=ep,
                x=t["x_before"].astype(int), act=act, rnd=t["random"], q=t["q"].astype(np.float64))


def weights(call):
    return load_weights(ROOT / "log" / "calls" / f"{int(call):03d}" / "weights.npz")
