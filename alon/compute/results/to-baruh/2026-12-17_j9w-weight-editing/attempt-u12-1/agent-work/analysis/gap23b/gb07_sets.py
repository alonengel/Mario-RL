"""Situation sets in the pipe-2 / gap-2-3 / pipe-3 scene for calls 0-5 (valid rows of cache4), from the state table.

Flights = maximal runs of airborne rows (not on_ground) of one game between ground contacts.
  start  = the ground row before the flight (take-off row or walk-off row), end = the ground row after it.
Sets (masks over valid rows, per call):
  GD      gap descent: airborne, x 641-700, not rising (dy >= 0 or apex), in a flight that ends with a gap touchdown
          (end row: x 641-735, feet >= 66). rel = decisions before the touchdown (1 = PRE). HIGH = feet <= 60.
  GA      gap ascent: airborne, rising (dy <= -1), in a flight that started on the gap floor (start: x 641-735,
          feet >= 66), i.e. the pipe-3 run-up jumps; k = decisions since the take-off (1 = K1).
  TH      top-hop ascent: airborne, rising, in a flight that started on the pipe-2 top (start x 596-640, feet <= 58)
          with a jump (start row is a jump_start).
  APEX23  gap23 definition: airborne, x 596-640, feet <= 50, flight started with a ground jump (feet >= 66) at
          x 480-585.
  TD      gap touchdown rows (end rows of GD flights).
  LJA     long-jump ascent: rising rows of flights that started with a ground jump at x 480-590 (K1.. over pipe 2).
Writes sets_gb.npz: per call c: c{c}_GD, c{c}_rel, c{c}_GA, c{c}_k, c{c}_TH, c{c}_APEX, c{c}_TD, c{c}_LJA (aligned
with cache4 rows), and prints counts.
Usage: python work/analysis/gap23b/gb07_sets.py"""
import numpy as np
from gblib import load, HERE, CALLS, cache

out = {}
for call in CALLS:
    res, tr, z = load(call)
    c = cache(call)
    rows = c["rows"]
    n = len(tr["episode"])
    ep, st, xb = tr["episode"], tr["step"], tr["x_before"]
    ft = z["mario_row_bottom"]
    og = z["on_ground"].astype(bool)
    dy = z["dy"]
    js = z["jump_start"].astype(bool)
    GD = np.zeros(n, bool)
    REL = np.zeros(n, np.int16)
    GA = np.zeros(n, bool)
    K = np.zeros(n, np.int16)
    TH = np.zeros(n, bool)
    AP = np.zeros(n, bool)
    TD = np.zeros(n, bool)
    LJA = np.zeros(n, bool)
    i = 0
    while i < n:
        if og[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and ep[j + 1] == ep[i] and st[j + 1] == st[j] + 1 and not og[j + 1]:
            j += 1
        # flight rows i..j
        s = i - 1 if i - 1 >= 0 and ep[i - 1] == ep[i] and st[i - 1] == st[i] - 1 else -1
        e = j + 1 if j + 1 < n and ep[j + 1] == ep[i] and st[j + 1] == st[j] + 1 else -1
        fl = np.arange(i, j + 1)
        rising = np.isfinite(dy[fl]) & (dy[fl] <= -1)
        if e >= 0 and 641 <= xb[e] <= 735 and ft[e] >= 66:
            TD[e] = True
            sel = fl[(xb[fl] >= 641) & (xb[fl] <= 700) & ~rising]
            GD[sel] = True
            REL[sel] = (e - sel).astype(np.int16)
        if s >= 0 and 641 <= xb[s] <= 735 and ft[s] >= 66:
            sel = fl[rising]
            GA[sel] = True
            K[sel] = (sel - s).astype(np.int16)
        if s >= 0 and 596 <= xb[s] <= 640 and 0 <= ft[s] <= 58 and js[s]:
            TH[fl[rising]] = True
        if s >= 0 and js[s] and ft[s] >= 66 and 480 <= xb[s] <= 585:
            AP[fl[(xb[fl] >= 596) & (xb[fl] <= 640) & (ft[fl] >= 0) & (ft[fl] <= 50)]] = True
        if s >= 0 and js[s] and ft[s] >= 66 and 480 <= xb[s] <= 590:
            LJA[fl[rising]] = True
        i = j + 1
    for nm, arr in (("GD", GD), ("rel", REL), ("GA", GA), ("k", K), ("TH", TH), ("APEX", AP), ("TD", TD), ("LJA", LJA)):
        out[f"c{call}_{nm}"] = arr[rows]
    hi = GD[rows] & (ft[rows] <= 60) & (ft[rows] >= 0)
    print(f"call {call}: GD {GD[rows].sum()} (HIGH ft<=60: {hi.sum()}), TD {TD[rows].sum()}, GA {GA[rows].sum()}, "
          f"TH {TH[rows].sum()}, APEX {AP[rows].sum()}, LJA {LJA[rows].sum()}")
np.savez_compressed(HERE / "sets_gb.npz", **out)
