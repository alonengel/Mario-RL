"""Rows (calls 0-5, non-random) where step 4's G1R ramp (units 5/6 = 122 copies at 18.5 / 20.5, R+B +5.75 / -5.75)
decides try4's greedy action, and rows where step 3's E122 vote (0.6*h122 on A) decides it: zone, state, A held before,
dc1, pre122, greedy with and without the unit(s). Shows whether these 122-based edits act at the post-pit-2 pair.
Output: out_q19_g1r_rows.txt"""
import numpy as np

from q00_lib import HERE, load, SH, ZNAMES, vstate, CALLS, try4

w = try4()
W9 = w["9.weight"].astype(np.float64)
lines = []
for call in CALLS:
    d = load(call)
    h = np.maximum(d["pre4"].astype(np.float64), 0)
    q = d["Q4"].astype(np.float64)
    g = q.argmax(1)
    qa = q - h[:, 5:6] * W9[:, 5][None, :] - h[:, 6:7] * W9[:, 6][None, :]
    ga = qa.argmax(1)
    e = np.zeros(12)
    e[5] = 0.6
    qe = q - h[:, 122:123] * e[None, :]
    ge = qe.argmax(1)
    for tag, alt in (("G1R", ga), ("E122", ge)):
        for k in np.flatnonzero((alt != g) & ~d["random"] & (d["x_before"] >= 1424) & (d["x_before"] <= 1600)):
            lines.append(f"{tag:4s} c{call} e{d['episode'][k]:2d} s{d['step'][k]:3d} x{d['x_before'][k]:5d} {vstate(d, k)} "
                         f"Ap{d['s_a_held_prev'][k]:2d} dc1 {d['dc1'][k]:5.1f} p122 {d['pre4'][k, 122]:5.1f} "
                         f"try4 {SH[g[k]]:>3s}, without {SH[alt[k]]:>3s} | max x {d['ep_max'][k]}")
    n_g1r = ((ga != g) & ~d["random"])
    zs = {}
    for k in np.flatnonzero(n_g1r):
        zs[ZNAMES[d["zone"][k]]] = zs.get(ZNAMES[d["zone"][k]], 0) + 1
    lines.append(f"call {call}: G1R decides {n_g1r.sum()} rows: " + ", ".join(f"{a} {b}" for a, b in zs.items()))
(HERE / "out_q19_g1r_rows.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
