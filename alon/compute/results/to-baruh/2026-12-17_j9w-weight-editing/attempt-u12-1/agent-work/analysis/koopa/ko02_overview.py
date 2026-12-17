"""Every far game (max x > 1540) of the given calls, every decision from x >= XLO to the end, under step 4 (try4).
Columns: s, x, dx, recorded action (* random), G4 = try4 greedy (exact cache), aP4 = try4 a_pref, gap4 (top1 - top2, and
the runner-up), feet row + tag (G ground, ^ rising, v falling, - apex/unknown, CJ can jump), Ah (A held in the previous
decision), h122, pre of units 129 93 26, active copy units (0 1 2 4 5 6 7 10 12), Koopa interval and dK (= Koopa centre -
(x + 8)), Goomba distances (f05 blobs | goomba.py).
Usage: python work/analysis/koopa/ko02_overview.py CALL [CALL ...] [--xlo X] > work/analysis/koopa/out_ko02_cN.txt
"""
import sys
import numpy as np
from kolib import load, cache, short, tag, koopa_goombas, a_pref

args = [a for a in sys.argv[1:] if not a.startswith("--")]
XLO = 1424
if "--xlo" in sys.argv:
    XLO = int(sys.argv[sys.argv.index("--xlo") + 1])
    args = [a for a in args if a != str(XLO)]
COPY = (0, 1, 2, 4, 5, 6, 7, 10, 12)
for call in map(int, args):
    res, tr, z = load(call)
    c = cache(call)
    pos = {r: k for k, r in enumerate(c["rows"])}
    for r in res["episodes"]:
        if r["max_x"] <= 1540:
            continue
        e = r["episode"]
        m = np.flatnonzero((tr["episode"] == e) & (tr["x_before"] >= XLO))
        m = np.arange(m[0], np.flatnonzero(tr["episode"] == e)[-1] + 1)
        print(f"=== call {call} game {e}: max x {r['max_x']}, {r['end']}, length {r['length']}")
        for i in m:
            xb = int(tr["x_before"][i])
            if i not in pos:
                print(f" s{tr['step'][i]:4d} x{xb:5d} (no full observation)")
                continue
            k = pos[i]
            pre = c["pre"][k].astype(np.float64)
            h = np.maximum(pre, 0)
            q = c["q4"][k].astype(np.float64)
            od = np.argsort(-q)
            g4 = int(od[0])
            kp, blobs, gs = koopa_goombas(tr, z, i)
            ks = f"K{kp[0]:5.0f}-{kp[1]:4.0f} dK{0.5 * (kp[0] + kp[1]) - xb - 8:+5.0f}" if kp else " " * 20
            gb = " ".join(f"{b - xb - 8:+.0f}" for b in blobs)
            gg = " ".join(f"{g - xb - 8:+.0f}" for g in gs)
            cu = " ".join(f"u{u}={h[u]:.1f}" for u in COPY if h[u] > 0)
            dx = z["dx"][i]
            print(f" s{tr['step'][i]:4d} x{xb:5d} dx{dx:+3.0f} {short(tr['action'][i]):>3s}{'*' if tr['random'][i] else ' '}"
                  f" G4 {short(g4):>3s} aP {a_pref(q):+6.2f} gap {q[od[0]] - q[od[1]]:5.2f}({short(od[1]):>3s})"
                  f" ft{z['mario_row_bottom'][i]:3d} {tag(z, i)} Ah{z['a_held_prev'][i]:+d}"
                  f" p122 {pre[122]:+6.1f} p129 {pre[129]:+6.1f} p93 {pre[93]:+6.1f} p26 {pre[26]:+6.1f}"
                  f" {ks} G[{gb}|{gg}] {cu}")
