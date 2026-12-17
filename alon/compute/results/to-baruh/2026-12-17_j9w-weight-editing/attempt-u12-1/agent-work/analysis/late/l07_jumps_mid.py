"""The jump after the pit-1 landing (take-off at x 1140-1200) in every game that reached it, both calls.
For each: take-off row, hold length, k1..k4 actions and a_pref (recorded), outcome. Then the top hidden units
(try1 network, exact forward on the recorded observation) at k0..k3, and the a_pref decomposition at k1.
Usage: python work/analysis/late/l07_jumps_mid.py"""
import numpy as np
from latelib import load, short, load_weights, qh, obs_for, stack_index, ROOT, A_ACT, NONA_ACT

w1 = load_weights(ROOT / "work" / "try1.npz")
W9 = w1["9.weight"].astype(np.float64)
b9 = w1["9.bias"].astype(np.float64)

# (call, ep, take-off step, outcome) found from l06 dumps; the take-off = first A press on the ground after landing
CASES = [(1, 9, 130, "died 1244 (landed on mid blocks)"), (1, 10, 224, "died 1242 (landed on mid blocks)"),
         (1, 13, 124, "died 1242 (landed on mid blocks)"), (0, 9, 133, "died 1244 (air contact over mid blocks)"),
         (0, 12, 267, "died 1231 (hit side of mid blocks)"),
         (1, 3, 199, "passed under"), (1, 5, 295, "passed under"), (1, 24, 299, "passed under"),
         (1, 6, 183, "passed under"), (1, 26, 191, "passed under"), (0, 2, 352, "passed under (blocked by side first)")]
data = {c: load(c) for c in (0, 1)}
print("call ep take-off: x | k0..k5 actions (aP) | outcome")
rows_by_k = {k: [] for k in range(5)}
for call, e, s0, outc in CASES:
    res, tr, z = data[call]
    line = []
    for k in range(6):
        m = np.flatnonzero((tr["episode"] == e) & (tr["step"] == s0 + k))
        if len(m) == 0:
            break
        i = int(m[0])
        line.append(f"{short(tr['action'][i])}{'*' if tr['random'][i] else ''}({z['a_pref'][i]:+.2f},ft{z['mario_row_bottom'][i]})")
        if k < 5:
            rows_by_k[k].append((call, i))
    x0 = tr["x_before"][np.flatnonzero((tr["episode"] == e) & (tr["step"] == s0))[0]]
    print(f"c{call} e{e:2d} s{s0} x{x0}: " + " ".join(line) + f" | {outc}")

# hidden activations (exact) at k0..k3
print("\nTop units (try1) by mean activation at k1 rows; columns: deaths (5) | passes (6)")
H = {}
for k in range(4):
    for call, i in rows_by_k[k]:
        res, tr, z = data[call]
        obs = obs_for(tr, np.array([i]))
        q, h = qh(w1, obs)
        H[(k, call, i)] = (q[0], h[0])
for k in (0, 1, 2):
    hs = np.array([H[(k, c, i)][1] for c, i in rows_by_k[k]])
    order = np.argsort(-hs.mean(0))[:22]
    print(f"k{k}: " + "  ".join(f"u{u}:" + ",".join(f"{v:.0f}" for v in hs[:, u]) for u in order[:12]))
# decomposition of a_pref at k1: best A action vs best non-A action contributions
print("\nk1 decomposition: Q[RA]-Q[RB] and Q[RAB]-Q[RB] per unit (largest |contribution|, mean over the 11 cases)")
hs = np.array([H[(1, c, i)][1] for c, i in rows_by_k[1]])
for a, b in ((2, 3), (4, 3)):
    contrib = hs * (W9[a] - W9[b])[None, :]
    tot = contrib.sum(1) + b9[a] - b9[b]
    order = np.argsort(-np.abs(contrib.mean(0)))[:14]
    print(f" {short(a)}-{short(b)} totals: " + " ".join(f"{t:+.2f}" for t in tot))
    for u in order:
        print(f"   u{u:3d} W9diff {W9[a,u]-W9[b,u]:+.3f} contrib " + " ".join(f"{v:+6.2f}" for v in contrib[:, u]))
