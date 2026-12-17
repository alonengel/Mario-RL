"""Pit-edge rows (both pits) in calls 000 and 001: chosen action, A state, phase, u37, u137 and the gap between the
chosen action and R+A+B / R+A, plus u37's share of that gap (u37 * (W9[a,37] - W9[RAB,37])). Rows with x in
1040-1110 (first pit, which starts at about x 1104) and 1320-1380 (second pit, about 1376), Qmax > 20."""
import numpy as np

from lz_common import HERE, ROOT, HAS_A, SHORT, exact_hidden, load_trace, load_weights, ep_rows

w = load_weights(ROOT / "log/calls/001/weights.npz")
W9 = w["9.weight"].astype(np.float64)
for call in (0, 1):
    t, res = load_trace(call)
    if call == 0:
        z = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
        rows, h, q = z["rows"], z["h"], z["q"]
        ph = np.load(ROOT / "work/analysis/jump-phase/labels.npz")["phase"]
    else:
        rows, h, q = exact_hidden(1)
        ph = np.load(HERE / "loc_001.npz")["phase"]
    pos_of = {r: j for j, r in enumerate(rows)}
    x = t["x_before"]
    for lo, hi in ((1040, 1110), (1320, 1380)):
        print(f"\n===== call {call}, x {lo}-{hi}")
        for e in range(30):
            rr = ep_rows(t, e)
            sel = [p for p, r in enumerate(rr) if lo <= x[r] < hi and r in pos_of and q[pos_of[r]].max() > 20]
            if not sel:
                continue
            out = []
            for p in sel:
                r = rr[p]; j = pos_of[r]
                a = int(t["action"][r])
                held = p > 0 and HAS_A[t["action"][rr[p - 1]]]
                g = q[j, a] - q[j, 4]
                s37 = h[j, 37] * (W9[a, 37] - W9[4, 37])
                out.append(f"{x[r]}:{SHORT[a]}{'*' if t['random'][r] else ''}{'H' if held else ''}:{'GUDA?'[int(ph[r])]}"
                           f" u37={h[j, 37]:.0f} gap={g:.1f}({s37:.1f})")
            print(f" e{e:2d} max {res['episodes'][e]['max_x']:4d}: " + " | ".join(out))
