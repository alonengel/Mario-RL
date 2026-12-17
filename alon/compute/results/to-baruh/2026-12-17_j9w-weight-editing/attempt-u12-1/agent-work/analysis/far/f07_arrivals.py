"""Every far game (max x > 1540) of calls 0-4, every decision from x >= XLO (default 1424) to the end.
Columns:
  s, x, dx, recorded action (* random), G3 = step-3 greedy (exact, cache3), G2 = step-2 greedy (step 3 minus its three
  edits; unit 4 of try2 is a dead unit, recomputed exactly from the far features), aP3 = step-3 a_pref, gap3 = Q[top1] -
  Q[top2] (step 3), feet row + tag (G ground, ^ rising, v falling, CJ can jump), Ah (A held in the previous decision),
  h122 (its step-3 A vote is 0.6*h122), '122!' when removing that vote changes the step-3 greedy, copy units active
  (u0 u1 u2 u4 u7 u10), pre139, and the ground objects ahead (f05 detector): [x0-x1 rTOP-rBOT].
Usage: python work/analysis/far/f07_arrivals.py [XLO] > work/analysis/far/out_f07_arrivals.txt
"""
import sys
import numpy as np
from farlib import load, short, tag, HERE, step
from f05_objects import objects_in

XLO = int(sys.argv[1]) if len(sys.argv) > 1 else 1424
w2, w3 = step(2), step(3)
W9_3, b9 = w3["9.weight"].astype(np.float64), w3["9.bias"].astype(np.float64)
W9_2 = w2["9.weight"].astype(np.float64)
for call in (0, 2, 4):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache3_{call:03d}.npz"))
    rows, pre, q3 = c["rows"], c["pre"].astype(np.float64), c["q3"].astype(np.float64)
    far_rows, far_feat = c["far_rows"], c["far_feat"].astype(np.float64)
    pos = {r: k for k, r in enumerate(rows)}
    fpos = {r: k for k, r in enumerate(far_rows)}
    for r in res["episodes"]:
        if r["max_x"] <= 1540:
            continue
        e = r["episode"]
        m = np.flatnonzero((tr["episode"] == e) & (tr["x_before"] >= XLO))
        m = m[m >= m[0]]
        print(f"=== call {call} game {e}: max x {r['max_x']}, {r['end']}")
        for i in m:
            if i not in pos:
                continue
            k = pos[i]
            h = np.maximum(pre[k], 0)
            q = q3[k]
            # step-2 Q: remove step-3 edits
            h4_2 = max(0.0, float(far_feat[fpos[i]] @ w2["7.weight"][4].astype(np.float64) + w2["7.bias"][4])) \
                if i in fpos else 0.0
            q2 = q - h[4] * W9_3[:, 4] + h4_2 * W9_2[:, 4]
            q2[5] -= 0.6 * h[122]
            q2[3] -= 8.0 * h[10]
            g3, g2 = int(np.argmax(q)), int(np.argmax(q2))
            qn = q.copy()
            qn[5] -= 0.6 * h[122]
            dec122 = int(np.argmax(qn)) != g3
            od = np.argsort(-q)
            ap = q[[2, 4, 5, 7, 9]].max() - q[[0, 1, 3, 6, 8, 10, 11]].max()
            cu = " ".join(f"u{u}={h[u]:.1f}" for u in (0, 1, 2, 4, 7, 10) if h[u] > 0)
            cam = int(z["camera_x"][i])
            obs = objects_in(tr["picture"][i], cam, z, i, 18)
            xb = int(tr["x_before"][i])
            ob = " ".join(f"[{a:.0f}-{b:.0f} r{r0}-{r1}]" for a, b, r0, r1, n, sg in obs
                          if r1 >= 64 and b > xb - 4 and a < xb + 220 and n >= 6)
            dx = z["dx"][i]
            print(f" s{tr['step'][i]:4d} x{xb:5d} dx{dx:+3.0f} {short(tr['action'][i]):>3s}{'*' if tr['random'][i] else ' '}"
                  f" G3 {short(g3):>3s} G2 {short(g2):>3s} aP3 {ap:+6.2f} gap3 {q[od[0]] - q[od[1]]:5.2f}({short(od[1])})"
                  f" ft{z['mario_row_bottom'][i]:3d} {tag(z, i)} Ah{z['a_held_prev'][i]:+d} h122 {h[122]:5.1f}"
                  f"{' 122!' if dec122 else '     '} p139 {pre[k, 139]:+6.1f} {cu} | {ob}")
