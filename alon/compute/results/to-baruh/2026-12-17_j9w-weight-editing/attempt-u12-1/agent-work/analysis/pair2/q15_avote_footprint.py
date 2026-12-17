"""Linear what-if (try4 cache) of an A vote from a thresholded copy: h = relu(pre_U - T), Q[A] += W * h.
Counts the non-random rows (calls 0-5) whose try4 greedy flips to A, by zone and vertical state, and lists the flips in
the pair approach (x 1440-1530) with x, dc1, Mario's screen x and whether A was held before (a take-off needs A released).
Usage: python work/analysis/pair2/q15_avote_footprint.py U T W"""
import sys

import numpy as np

from q00_lib import HERE, load, SH, HA, ZNAMES, vstate, CALLS

u, T, W = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
lines = [f"A vote: unit {u}, threshold {T}, push +{W} on A"]
byz = {}
pair = []
for call in CALLS:
    d = load(call)
    q = d["Q4"].astype(np.float64)
    g = q.argmax(1)
    h = np.maximum(d["pre4"][:, u].astype(np.float64) - T, 0)
    qn = q.copy()
    qn[:, 5] += W * h
    gn = qn.argmax(1)
    ch = (gn != g) & ~d["random"]
    for k in np.flatnonzero(ch):
        key = f"{ZNAMES[d['zone'][k]]}/{vstate(d, k)}"
        byz[key] = byz.get(key, 0) + 1
        if 1440 <= d["x_before"][k] <= 1530:
            pair.append(f"c{call} e{d['episode'][k]} s{d['step'][k]} x{d['x_before'][k]} {vstate(d, k)} Ap{d['s_a_held_prev'][k]} "
                        f"dc1 {d['dc1'][k]:.0f} msx {d['s_mario_screen_x'][k]} {SH[g[k]]}->{SH[gn[k]]}")
lines.append("flips by zone/state: " + ", ".join(f"{k} {v}" for k, v in sorted(byz.items(), key=lambda t: -t[1])))
lines.append(f"pair-approach flips ({len(pair)}):")
lines += ["  " + p for p in pair]
out = HERE / f"out_q15_avote_u{u}_T{T:g}.txt"
out.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
