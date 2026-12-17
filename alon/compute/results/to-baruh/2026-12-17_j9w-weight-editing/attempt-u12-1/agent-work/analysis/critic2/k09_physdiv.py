"""Physical divergence between two calls (default call 4 vs call 2), per game.
- first differing recorded action (as in k02),
- first differing picture (the newest frame of a decision's observation; identical pictures mean the screen is the same),
- every decision with a differing action between those two points, with the edit that decides it on the later call's
  observation (removing E122 / E10 / E4 alone from try3 changes the greedy action) and the state (ground/air, A held).
The cause of a physical divergence is among the differing actions before the first differing picture.
Usage: python work/analysis/critic2/k09_physdiv.py [LATER EARLIER]"""
import sys

import numpy as np

from k00_lib import load, nets, SH, HA, full_rows, state_str, ZNAMES

later, earlier = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (4, 2)
W3 = nets(["try3"])["try3"]["9.weight"].astype(np.float64)
d = load(later)
res_e, tr_e, _ = full_rows(earlier)
res_l, tr_l, _ = full_rows(later)
h = np.maximum(d["pre3"].astype(np.float64), 0)
q3 = d["Q_try3"].astype(np.float64)
g3 = q3.argmax(1)
terms = {"E122": np.zeros_like(q3), "E10": np.zeros_like(q3), "E4": h[:, [4]] * W3[:, 4][None, :]}
terms["E122"][:, 5] = 0.6 * h[:, 122]
terms["E10"][:, 3] = 8.0 * h[:, 10]
dec = {k: (q3 - t).argmax(1) != g3 for k, t in terms.items()}
row_of = {(int(e), int(s)): i for i, (e, s) in enumerate(zip(d["episode"], d["step"]))}
for ep in range(30):
    me = np.flatnonzero(tr_e["episode"] == ep)
    ml = np.flatnonzero(tr_l["episode"] == ep)
    n = min(len(me), len(ml))
    da = np.flatnonzero(tr_e["action"][me[:n]] != tr_l["action"][ml[:n]])
    dp = np.flatnonzero([not np.array_equal(tr_e["picture"][me[k]], tr_l["picture"][ml[k]]) for k in range(n)])
    mx_e, mx_l = res_e["episodes"][ep]["max_x"], res_l["episodes"][ep]["max_x"]
    if not len(da) and not len(dp):
        print(f"e{ep:2d}: identical over {n} decisions ({mx_e} -> {mx_l})")
        continue
    ka = da[0] if len(da) else n
    kp = dp[0] if len(dp) else n
    print(f"e{ep:2d}: first differing action s{tr_l['step'][ml[ka]] if ka < n else -1}, first differing picture "
          f"s{tr_l['step'][ml[kp]] if kp < n else -1} (x {tr_l['x_before'][ml[kp]] if kp < n else -1}); "
          f"max x {mx_e} -> {mx_l} ({mx_l - mx_e:+d})")
    for k in da[da < kp]:
        st = int(tr_l["step"][ml[k]])
        i = row_of.get((ep, st))
        who = ",".join(e for e in dec if i is not None and dec[e][i]) if i is not None else "n/a"
        sstr = state_str(d, i) if i is not None else "?"
        ft = d["mario_row_bottom"][i] if i is not None else -1
        print(f"      s{st:3d} x{tr_l['x_before'][ml[k]]:5d} {sstr:4s} ft{ft:3d} "
              f"{SH[tr_e['action'][me[k]]]:>3s}{'*' if tr_e['random'][me[k]] else ''} -> "
              f"{SH[tr_l['action'][ml[k]]]:<3s}{'*' if tr_l['random'][ml[k]] else ''} decided by {who}")
