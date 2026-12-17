"""Linear what-if (try4 cache) of a Left veto from a thresholded copy: h = relu(pre_U - T), Q[L, LA, LB, LAB] -= W * h.
Counts the non-random rows (calls 0-5) whose try4 greedy flips from Left to non-Left, by zone, and lists the flips in the
pair approach (x 1440-1530) with the replacement action. Used to document the 'Left veto at the pair' option with the
handle units of the earlier reports (228, 421, 486); T is set just below the pair-approach Left rows it must reach.
Usage: python work/analysis/pair2/q14_leftveto_footprint.py U T W"""
import sys

import numpy as np

from q00_lib import HERE, load, SH, HL, ZNAMES, vstate, CALLS

u, T, W = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
lines = [f"Left veto: unit {u}, threshold {T}, push -{W} on L/LA/LB/LAB"]
byz = {}
pair = []
for call in CALLS:
    d = load(call)
    q = d["Q4"].astype(np.float64)
    g = q.argmax(1)
    h = np.maximum(d["pre4"][:, u].astype(np.float64) - T, 0)
    qn = q.copy()
    qn[:, HL] -= W * h[:, None]
    gn = qn.argmax(1)
    ch = (gn != g) & ~d["random"]
    for k in np.flatnonzero(ch):
        zn = ZNAMES[d["zone"][k]]
        byz[zn] = byz.get(zn, 0) + 1
        if 1440 <= d["x_before"][k] <= 1530:
            pair.append(f"c{call} e{d['episode'][k]} s{d['step'][k]} x{d['x_before'][k]} {vstate(d, k)} "
                        f"{SH[g[k]]}->{SH[gn[k]]} (max x {d['ep_max'][k]})")
lines.append("flips by zone: " + ", ".join(f"{k} {v}" for k, v in sorted(byz.items(), key=lambda t: -t[1])))
lines.append(f"pair-approach flips ({len(pair)}): " + "; ".join(pair))
out = HERE / f"out_q14_leftveto_u{u}_T{T:g}.txt"
out.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
