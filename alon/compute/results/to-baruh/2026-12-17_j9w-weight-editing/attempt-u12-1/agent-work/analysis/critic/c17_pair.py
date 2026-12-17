"""The Goomba pair after pit 2 (deaths at x 1518-1528 in calls 2 and 3): what the copy units did in the last decisions.
For every game of calls 1-3 that got beyond x 1430: decisions from x 1430 to the end (or x 1560) with the action, try-net
greedy, a_pref, pre189 / pre37 / pre139 and which copy units decide; plus, per game, the decisions where unit 1 decided
and the counterfactual greedy without it.
Usage: python work/analysis/critic/c17_pair.py"""
import numpy as np

from crlib import load, nets, COPIES, SH, HA, CALL_NET

W = nets()
for call in (1, 2, 3):
    d = load(call)
    net = CALL_NET[call] if call >= 2 else "try2"
    W9 = W[net]["9.weight"].astype(np.float64)
    pre = d["pre2"].astype(np.float64)
    Q = d[f"Q_{net}"].astype(np.float64)
    for ep in range(30):
        m = np.flatnonzero((d["episode"] == ep) & (d["x_before"] >= 1430))
        if not len(m):
            continue
        mx = d["res"]["episodes"][ep]["max_x"]
        print(f"\n--- call {call} ep {ep} (net {net}) max x {mx} {d['res']['episodes'][ep]['end']}")
        for i in m:
            if d["x_before"][i] > 1560:
                break
            g = Q[i].argmax()
            ap = Q[i, HA].max() - Q[i, ~HA].max()
            st = "gnd" if d["on_ground"][i] else ("asc" if d["ascending"][i] else ("desc" if d["descending"][i] else "air"))
            dec = []
            for u in COPIES:
                h = max(pre[i, u], 0)
                if h > 0:
                    q0 = Q[i] - h * W9[:, u]
                    dec.append(f"u{u}={h:.1f}" + (f"[{SH[q0.argmax()]}->{SH[g]}]" if q0.argmax() != g else ""))
            print(f"  s{d['step'][i]:3d} x{d['x_before'][i]:5d} {st:4s} feet{d['mario_row_bottom'][i]:3d} took "
                  f"{SH[d['action'][i]]:>3s}{'*' if d['random'][i] else ' '} greedy {SH[g]:>3s} aP{ap:+6.2f} "
                  f"pre189 {pre[i, 189]:6.2f} pre37 {pre[i, 37]:6.2f} pre139 {pre[i, 139]:6.2f} " + " ".join(dec))
