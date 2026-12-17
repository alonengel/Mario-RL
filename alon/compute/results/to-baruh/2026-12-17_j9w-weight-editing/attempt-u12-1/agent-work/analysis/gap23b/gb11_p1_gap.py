"""Does step 3's P1 vote (9.weight[5,122] += 0.6: unit 122 'Goomba ahead on the ground' votes for A) or step 4's G1R ramp
(units 5/6 on unit 122, R+B) act in the gap 2-3 (x 560-735)? For every valid row of calls 0-5 in that window: h122
(step 4), the P1 contribution 0.6*h122 to Q[A], G1R push, and whether removing P1 (or G1R) changes the step-4 greedy
action (and its A status). Lists the changed rows.
Usage: python work/analysis/gap23b/gb11_p1_gap.py"""
import numpy as np
from gblib import load, HERE, CALLS, cache, HA, SHORT, vstate, W4

w = W4()
W9 = w["9.weight"].astype(np.float64)
b9 = w["9.bias"].astype(np.float64)
for call in CALLS:
    res, tr, z = load(call)
    c = cache(call)
    rows = c["rows"]
    pre = c["pre"].astype(np.float64)
    h = np.maximum(pre, 0)
    q = h @ W9.T + b9
    g = q.argmax(1)
    x = tr["x_before"][rows]
    sel = np.flatnonzero((x >= 560) & (x <= 735))
    qn = q.copy()
    qn[:, 5] -= 0.6 * h[:, 122]
    gn = qn.argmax(1)
    qg = q - (h[:, 5:6] * W9[:, 5][None, :] + h[:, 6:7] * W9[:, 6][None, :])
    gg = qg.argmax(1)
    ch = sel[gn[sel] != g[sel]]
    chA = ch[HA[gn[ch]] != HA[g[ch]]]
    chg = sel[gg[sel] != g[sel]]
    print(f"call {call}: rows x 560-735 {len(sel)}; h122 > 0 in {(h[sel, 122] > 0).sum()}, max h122 {h[sel, 122].max():.2f}; "
          f"P1 decides the greedy action in {len(ch)} rows (A status in {len(chA)}); G1R units 5/6 active in "
          f"{((h[sel, 5] > 0) | (h[sel, 6] > 0)).sum()} rows, decide {len(chg)}")
    for k in ch[:12]:
        i = rows[k]
        print(f"   e{tr['episode'][i]} s{tr['step'][i]} x{x[k]} ft{z['mario_row_bottom'][i]}{vstate(z, i)} h122 {h[k, 122]:.2f} "
              f"step4 {SHORT[g[k]]} -> without P1 {SHORT[gn[k]]}")
