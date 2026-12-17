"""Handle scan for the failing ground arrivals (Mario far right on the screen, msx >= 132): is any trained unit high on
the take-off-window rows of those arrivals and low everywhere an A press must not be added?

Target T: ground rows (state on_ground or feet row 70-74 not rising), A released in the previous decision, x 1486-1508,
dc1 28-48, Mario screen x >= 132, calls 0-5 (any network; live units are the same function in every network).
Comparison sets:
  W  = the same window rows with msx <= 131 (where unit 122 already fires in time)
  E  = early pair-approach rows: ground, x 1440-1489, dc1 >= 49 (a jump there hits the brick face or bonks)
  O  = all rows outside x 1424-1545 (anywhere else in the level), split ground / air
Per unit: min/median over T; max over E, O-ground, O-air; coverage = # T rows above (max over E and O-ground) and above
max(E, O-all). Prints the top units by coverage and by the margin min(T) - max(E).
Output: out_q06_scan.txt.  Optional: --edc D (E uses dc1 >= D instead of 49; output out_q06_scan_eD.txt)"""
import sys

import numpy as np

from q00_lib import HERE, load, CALLS

EDC = 49
OUT = "out_q06_scan.txt"
if "--edc" in sys.argv:
    EDC = float(sys.argv[sys.argv.index("--edc") + 1])
    OUT = f"out_q06_scan_e{int(EDC)}.txt"
T, W, E, OG, OA = [], [], [], [], []
tags = []
for call in CALLS:
    d = load(call)
    pre = d["pre4"]
    x = d["x_before"]
    ft = d["s_mario_row_bottom"]
    gnd = d["s_on_ground"].astype(bool) | ((ft >= 70) & (ft <= 74) & ~d["s_ascending"].astype(bool))
    arel = d["s_a_held_prev"] == 0
    msx = d["s_mario_screen_x"]
    dc1 = d["dc1"]
    arr = d["ep_max"] >= 1440
    win = arr & gnd & arel & (x >= 1486) & (x <= 1508) & (dc1 >= 28) & (dc1 <= 48)
    t = win & (msx >= 132)
    w = win & (msx <= 131)
    e = arr & gnd & (x >= 1440) & (x <= 1489) & (dc1 >= EDC)
    o = (x < 1424) | (x > 1545)
    T.append(pre[t]); W.append(pre[w]); E.append(pre[e]); OG.append(pre[o & gnd]); OA.append(pre[o & ~gnd])
    for k in np.flatnonzero(t):
        tags.append(f"c{call} e{d['episode'][k]} s{d['step'][k]} x{x[k]} dc1 {dc1[k]:.0f} msx {msx[k]}")
T, W, E, OG, OA = (np.concatenate(v) for v in (T, W, E, OG, OA))
lines = [f"T (window, msx>=132): {len(T)} rows: " + "; ".join(tags),
         f"W (window, msx<=131): {len(W)} rows; E (early approach, dc1>={EDC:g}): {len(E)} rows; O ground {len(OG)}, "
         f"O air {len(OA)}"]
mxE, mxOG, mxOA = E.max(0), OG.max(0), OA.max(0)
lim1 = np.maximum(mxE, mxOG)
lim2 = np.maximum(lim1, mxOA)
cov1 = (T > lim1[None, :]).sum(0)
cov2 = (T > lim2[None, :]).sum(0)
margE = T.min(0) - mxE
order = np.lexsort((-margE, -cov1))
lines.append("\nunit | T min / med / max | W med | E max | O-gnd max | O-air max | T above max(E,O-gnd) | above max(E,O-all) | "
             "min(T)-max(E)")
for u in order[:25]:
    lines.append(f"{u:4d} | {T[:, u].min():6.1f} {np.median(T[:, u]):6.1f} {T[:, u].max():6.1f} | {np.median(W[:, u]):6.1f} | "
                 f"{mxE[u]:6.1f} | {mxOG[u]:6.1f} | {mxOA[u]:6.1f} | {cov1[u]:2d}/{len(T)} | {cov2[u]:2d}/{len(T)} | "
                 f"{margE[u]:+6.1f}")
lines.append("\nunits by min(T) - max(E) (separating the failing window rows from the early approach only):")
for u in np.argsort(-margE)[:15]:
    lines.append(f"{u:4d} | T min {T[:, u].min():6.1f} med {np.median(T[:, u]):6.1f} | E max {mxE[u]:6.1f} | "
                 f"O-gnd max {mxOG[u]:6.1f} | O-air max {mxOA[u]:6.1f} | W med {np.median(W[:, u]):6.1f}")
(HERE / OUT).write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
