"""Question (b): Left at the pit-1 edge. Every step-3 greedy-Left row (and every random Left) at x 1060-1110 in
calls 0-4, with ground/air, pit-1 zone, pre37 (step-2 EDGE unit 2 = relu(pre37 - 16.5) vetoes Left), the Left lead
over the best non-Left action and the best non-Left action, and the game's outcome. Then pre37 statistics: on the
ground at d 0-40 (x 1060-1100) and the maximum of pre37 outside the pit zones (x < 1040 or 1140 < x < 1360).
Usage: python p23_edge.py -> edge.txt
"""
import numpy as np

from p1lib import HERE, CALLS, cache, load, HOLDS_L, SHORT

zz = np.load(HERE / "zones.npz")
PZ = ["-", "DESC", "LAND", "HOP", "RUN", "LJTO", "LJASC", "HOPAIR", "F2GND", "P1AIR"]
lines = []
gnd37, out37 = [], []
for call in CALLS:
    c = cache(call)
    res, tr, z = load(call)
    rows = c["rows"]
    xb = tr["x_before"][rows]
    rb = z["mario_row_bottom"][rows]
    g = c["q"].argmax(1)
    rnd = tr["random"][rows].astype(bool)
    act = tr["action"][rows]
    p37 = c["pre"][:, 37]
    pz = zz[f"zone_{call}"][rows]
    for j in np.flatnonzero((xb >= 1060) & (xb <= 1110) & (HOLDS_L[g] | (rnd & HOLDS_L[act]))):
        q = c["q"][j]
        lead = q[HOLDS_L].max() - q[~HOLDS_L].max()
        alt = int(np.flatnonzero(~HOLDS_L)[q[~HOLDS_L].argmax()])
        e = int(tr["episode"][rows[j]])
        lines.append(f"c{call} e{e:2d} s{tr['step'][rows[j]]:3d} x {xb[j]} feet {rb[j]:3d} {'G' if 70 <= rb[j] <= 74 else 'a'} "
                     f"{PZ[pz[j]]:6s} step3 {SHORT[g[j]]:4s} rec {SHORT[act[j]]}{'*' if rnd[j] else ' '} lead {lead:+.2f} "
                     f"(next {SHORT[alt]}) pre37 {p37[j]:6.2f} | game max {res['episodes'][e]['max_x']}")
    gm = (xb >= 1060) & (xb <= 1100) & (rb >= 70) & (rb <= 74)
    gnd37.extend(p37[gm].tolist())
    om = (xb < 1040) | ((xb > 1140) & (xb < 1360))
    out37.append(p37[om].max())
g37 = np.array(gnd37)
lines.append(f"\npre37 on the ground at x 1060-1100 (d 0-40): n {len(g37)}, quantiles q10/q50/q90/max "
             f"{np.quantile(g37, [0.1, 0.5, 0.9]).round(2)} {g37.max():.2f}")
lines.append(f"pre37 maximum outside the pit zones (x < 1040 or 1140-1360), per call: {np.round(out37, 2)}")
(HERE / "edge.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
