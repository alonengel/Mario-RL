"""Debug helper: for one camscan row (call, episode, step, k), print Q of try2 with unit 10 at threshold 11 (no gate) and
of a candidate file, with and without unit 10, to check the gate arithmetic.
Usage: python work/analysis/critic/c32_debug_row.py CAND.npz CALL EP STEP K"""
import sys

import numpy as np

from crlib import HERE, ROOT, load, load_weights, SH

wc = load_weights(sys.argv[1])
t2 = load_weights(ROOT / "work" / "try2.npz")
c, ep, st, k = (int(a) for a in sys.argv[2:6])
S = dict(np.load(HERE / f"camscan_{k:+d}.npz"))
d = load(c)
i_local = int(np.flatnonzero((d["episode"] == ep) & (d["step"] == st))[0])
j = int(np.flatnonzero((S["call"] == c) & (S["idx"] == i_local))[0])
p = S["pre"][j].astype(np.float64)
print(f"pre139 {p[139]:.3f} pre367 {p[367]:.3f} recorded random {d['random'][i_local]}")
for name, w in (("cand", wc),):
    pp = p.copy()
    pp[10] = p[139] + float(w["7.bias"][10] - t2["7.bias"][139])
    pp[14] = p[367] + float(w["7.bias"][14] - t2["7.bias"][367])
    h = np.maximum(pp, 0)
    W9, b9 = w["9.weight"].astype(np.float64), w["9.bias"].astype(np.float64)
    q = h @ W9.T + b9
    q0 = q - h[10] * W9[:, 10]
    qg = q - h[14] * W9[:, 14]
    print(f"{name}: h10 {h[10]:.3f} h14 {h[14]:.3f} W9[3,10] {W9[3, 10]} W9[3,14] {W9[3, 14]}")
    for lab, qq in (("full", q), ("no unit 10", q0), ("no gate", qg)):
        top = np.argsort(-qq)[:3]
        print(f"   {lab:10s}: " + " ".join(f"{SH[a]} {qq[a]:.3f}" for a in top))
