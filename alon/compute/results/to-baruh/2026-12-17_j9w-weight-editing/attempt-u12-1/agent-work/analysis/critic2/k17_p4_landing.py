"""Unit 122 after pipe 4 (x 940-1000): does the A vote add hops at the short landing (the coin-flip hop that leads to the
pit-1 F2 deaths)? For every can-jump ground row (on_ground, A not held before) at x 940-1000 in calls 0-4: h122, the
greedy action of try3 without E122, the gap Q[greedy] - Q[A], and whether E122 flips it to A (a hop start).
Also every pipe-4 landing (first on_ground row at x 940-1000 after airborne rows): a_pref, h122, the next decision.
Usage: python work/analysis/critic2/k17_p4_landing.py"""
import numpy as np

from k00_lib import load, SH, HA, state_str

tot_rows = tot_act = tot_flip = tot_close = 0
for call in range(5):
    d = load(call)
    h = np.maximum(d["pre3"].astype(np.float64), 0)
    q3 = d["Q_try3"].astype(np.float64)
    qm = q3.copy()
    qm[:, 5] -= 0.6 * h[:, 122]
    gm, g3 = qm.argmax(1), q3.argmax(1)
    x = d["x_before"]
    sel = ((x >= 940) & (x < 1000) & d["on_ground"].astype(bool) & (d["a_held_prev"] == 0) & ~d["random"]
           & ~HA[gm])
    gapA = qm[np.arange(len(gm)), gm] - qm[:, 5]
    act = sel & (h[:, 122] > 0)
    flip = act & HA[g3]
    close = act & ~flip & (gapA - 0.6 * h[:, 122] < 1.0)
    tot_rows += sel.sum()
    tot_act += act.sum()
    tot_flip += flip.sum()
    tot_close += close.sum()
    print(f"call {call}: can-jump ground rows at x 940-1000 where try3-without-E122 does not press A: {sel.sum()}; "
          f"unit 122 active on {act.sum()}; E122 flips to A (hop start) on {flip.sum()}; within 1.0 of flipping "
          f"{close.sum()}")
    for i in np.flatnonzero(act):
        print(f"     e{d['episode'][i]:2d} s{d['step'][i]:3d} x{x[i]:4d} h122 {h[i,122]:.2f} greedy-without {SH[gm[i]]} "
              f"gap to A {gapA[i]:.2f} (vote {0.6 * h[i,122]:.2f}) -> try3 {SH[g3[i]]}; rec {SH[d['action'][i]]}")
print(f"\ntotal: {tot_rows} rows, unit 122 active {tot_act}, flipped {tot_flip}, within 1.0: {tot_close}")
