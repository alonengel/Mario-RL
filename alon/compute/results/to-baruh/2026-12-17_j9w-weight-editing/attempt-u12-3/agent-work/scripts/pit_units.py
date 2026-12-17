"""Units 37 / 382 / 432 around pit 1 and in the pipe-2 approach / level start (pre-activations from conv features).
python pit_units.py CALL [CALL...]"""
import sys

import numpy as np

from common import NAMES, ROOT, cached_features, load_trace, load_weights

HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
w = load_weights(ROOT / "base.npz")
U = [37, 382, 432]
for call in map(int, sys.argv[1:]):
    t, res = load_trace(call)
    rows, f = cached_features(call)
    z = f.astype(np.float32) @ w["7.weight"][U].T + w["7.bias"][U]
    pos = {r: j for j, r in enumerate(rows)}
    ep, x, act = t["episode"], t["x_before"], t["action"]
    print(f"=== call {call}: pit-1 approach rows x 1060-1112 (pre-activations z37 z382 z432)")
    for e in range(30):
        rr = [r for r in np.flatnonzero((ep == e) & (x >= 1060) & (x <= 1112)) if r in pos]
        if not rr:
            continue
        mx = res["episodes"][e]["max_x"]
        line = []
        for r in rr:
            j = pos[r]
            prevA = HAS_A[act[r - 1]] if ep[r - 1] == e else False
            line.append(f"{x[r]}:{NAMES[act[r]]}{'*' if t['random'][r] else ''}{'(Ah)' if prevA else ''}"
                        f"[{z[j, 0]:.0f}/{z[j, 1]:.1f}/{z[j, 2]:.0f}]")
        print(f" ep {e:2d} ({'DIED' if mx < 1140 else 'cross'} {mx}): " + "  ".join(line))
    for name, lo, hi in (("pipe-2 approach x500-594", 500, 594), ("start x<200", 0, 200), ("pit-2 approach x1330-1380", 1330, 1380)):
        m = np.array([(lo <= x[r] <= hi) for r in rows])
        if m.any():
            print(f"  {name}: n={m.sum()}  z37 p50/p90/max {np.percentile(z[m, 0], 50):.1f}/{np.percentile(z[m, 0], 90):.1f}/{z[m, 0].max():.1f}"
                  f"  z382 p50/p90/max {np.percentile(z[m, 1], 50):.1f}/{np.percentile(z[m, 1], 90):.1f}/{z[m, 1].max():.1f}"
                  f"  AND(z37+3*z382) p90/max {np.percentile(z[m, 0] + 3 * z[m, 1], 90):.1f}/{(z[m, 0] + 3 * z[m, 1]).max():.1f}")
