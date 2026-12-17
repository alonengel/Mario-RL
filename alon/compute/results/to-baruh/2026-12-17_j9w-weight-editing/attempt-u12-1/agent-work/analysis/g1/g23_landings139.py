"""Statistics only. Every landing in x 230-300 (call 0; identical to call 1 there): the decision before the landing, the
landing decision and the next one, with feet row, A held, try1 greedy/aPref, pre139, the apex (minimum feet row) of the
preceding flight and the x where that flight started. Shows when unit 139 responds strongly (> 12) and when weakly.
Landing = first decision with feet row >= 70 after >= 2 decisions with feet row < 70 (robust to the detector gaps in
front of the small hill).
Usage: python work/analysis/g1/g23_landings139.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g1lib import load_call_data, SH, apref  # noqa: E402

d = load_call_data(0)
ft = d["mario_row_bottom"]
ep, x = d["episode"], d["x_before"]
ap = apref(d["Q1"])
p139 = d["pre"][:, 139]
print(" ep  step  x_land | prev: x  ft  A? greedy aP  pre139 | land: A_held greedy aP pre139 | next: x greedy aP pre139 | apex ft, flight start x")
for i in range(2, len(x) - 1):
    if ep[i - 2] != ep[i] or not (230 <= x[i] <= 300):
        continue
    if 70 <= ft[i] <= 76 and 0 < ft[i - 1] < 70 and 0 < ft[i - 2] < 70:
        j = i - 1
        while j > 0 and ep[j] == ep[i] and (ft[j] < 70 or ft[j] < 0):
            j -= 1
        flight = slice(j + 1, i)
        apex = ft[flight][ft[flight] > 0].min() if (ft[flight] > 0).any() else -1
        n = i + 1 if ep[i + 1] == ep[i] else i
        print(f" {ep[i]:2d} {d['step'][i]:4d} {x[i]:5d} | {x[i-1]:4d} {ft[i-1]:3d} {int(d['action'][i-1] in (2,4,5,7,9))} {SH[d['g1'][i-1]]:3s} {ap[i-1]:+6.2f} {p139[i-1]:6.2f} |"
              f" {d['a_held_prev'][i]:2d} {SH[d['g1'][i]]:3s} {ap[i]:+6.2f} {p139[i]:6.2f} | {x[n]:4d} {SH[d['g1'][n]]:3s} {ap[n]:+6.2f} {p139[n]:6.2f} | {apex:3d} {x[j+1] if j + 1 < i else -1:4d}")
