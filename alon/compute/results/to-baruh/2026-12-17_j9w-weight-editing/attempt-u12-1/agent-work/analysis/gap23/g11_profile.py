"""Activation profile of chosen units over the situations of the pipe-2 / gap-2-3 zone (recorded hidden, calls 0-3).
Situations (state table; LJ = flight that started with a ground jump at x 480-585):
  RUN      on the ground, x 420-585
  LJrise   LJ flight, x < 596
  APEX23   LJ flight, x 596-640, feet row <= 50 (g09)
  LJlow    LJ flight, x 596-640, feet row > 50 (low arcs that will touch the pipe-2 top)
  LJdesc   LJ flight, x 641-735
  BASE     on the ground at x 586-595 (pipe-2 base)
  BASEjump airborne with the last ground contact at the base (standing jump), x < 641
  TOP      on the ground on the pipe-2 top (feet row <= 58, x 596-640)
  TOPair   airborne after leaving the pipe-2 top (last ground contact on the top), x 596-735
  GAPgnd   on the ground, x 641-721 ; P3BASE on the ground x 714-723
  BEYOND   x >= 736 (air / ground separately)
Usage: python work/analysis/gap23/g11_profile.py U [U ...]"""
import sys
import numpy as np
from g23lib import load, HERE

units = [int(a) for a in sys.argv[1:]]
cats = {}


def add(name, arr):
    cats.setdefault(name, []).append(arr)


for call in (0, 1, 2, 3):
    res, tr, z = load(call)
    ep, xb = tr["episode"], tr["x_before"]
    ft, og = z["mario_row_bottom"], z["on_ground"].astype(bool)
    js = z["jump_start"].astype(bool)
    n = len(ep)
    # last ground contact kind for each airborne row
    lastg_x = np.full(n, -1)
    lastg_ft = np.full(n, -1)
    lj = np.zeros(n, bool)
    cur_x, cur_ft, cur_lj = -1, -1, False
    for i in range(n):
        if i == 0 or ep[i] != ep[i - 1]:
            cur_x, cur_ft, cur_lj = -1, -1, False
        if og[i]:
            cur_x, cur_ft = xb[i], ft[i]
            cur_lj = bool(js[i] and ft[i] >= 66 and 480 <= xb[i] <= 585)
        else:
            lastg_x[i], lastg_ft[i] = cur_x, cur_ft
            lj[i] = cur_lj
        if og[i] and js[i]:
            pass
    air = ~og
    H = tr["hidden"][:, units].astype(np.float32)
    m = {
        "RUN": og & (xb >= 420) & (xb <= 585),
        "LJrise": air & lj & (xb < 596),
        "APEX23": air & lj & (xb >= 596) & (xb <= 640) & (ft <= 50) & (ft >= 0),
        "LJlow": air & lj & (xb >= 596) & (xb <= 640) & (ft > 50),
        "LJdesc": air & lj & (xb > 640) & (xb <= 735),
        "BASE": og & (xb >= 586) & (xb <= 595) & (ft >= 66),
        "BASEjump": air & (lastg_x >= 586) & (lastg_x <= 595) & (lastg_ft >= 66) & (xb < 641),
        "TOP": og & (ft <= 58) & (xb >= 596) & (xb <= 640),
        "TOPair": air & (lastg_ft <= 58) & (lastg_ft >= 0) & (lastg_x >= 596) & (lastg_x <= 640) & (xb <= 735),
        "GAPgnd": og & (xb > 640) & (xb < 714),
        "P3BASE": og & (xb >= 714) & (xb <= 723),
        "BEYONDair": air & (xb >= 736),
        "BEYONDgnd": og & (xb >= 736),
        "START-G1": xb < 420,
    }
    for k, v in m.items():
        add(k, H[v])
print("situation   n     | " + " | ".join(f"unit {u}: p5 / median / p95 / max" for u in units))
for k, v in cats.items():
    a = np.concatenate(v)
    if len(a) == 0:
        continue
    print(f"{k:10s} {len(a):5d} | " + " | ".join(
        f"{np.quantile(a[:, j], .05):6.2f} {np.median(a[:, j]):6.2f} {np.quantile(a[:, j], .95):6.2f} {a[:, j].max():6.2f}"
        for j in range(len(units))))
