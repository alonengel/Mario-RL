"""Margins of the new greedy action in state groups for an edited network (W9/b9-only edits use recorded features)."""
import sys

import numpy as np

from common import load, hidden_from, SHORT

d = load(feat=True)
x, q, rmax, ep = d["x"], d["q"], d["rmax"], d["ep"]
base = d["w"]
edit = dict(np.load(sys.argv[1]))
Hb = hidden_from(d["feat"], base["7.weight"], base["7.bias"])
He = Hb if np.array_equal(base["7.weight"], edit["7.weight"]) and np.array_equal(base["7.bias"], edit["7.bias"]) else \
    hidden_from(d["feat"], edit["7.weight"], edit["7.bias"])
Qb = Hb @ base["9.weight"].T + base["9.bias"]
Qe = He @ edit["9.weight"].T + edit["9.bias"]
mq = Qb.max(1)
G = {
    "p4pipe": (rmax < 905) & (x >= 880) & (x <= 900) & (mq < 15),
    "p4mid": (rmax < 905) & (rmax >= 880) & (x >= 826) & (x < 880) & (mq < 10),
    "p4edge": (rmax < 905) & (rmax >= 880) & (x >= 800) & (x <= 825) & (mq < 10),
    "p4appr": (rmax < 905) & (x >= 840) & (x <= 900) & (mq >= 15),
    "p3pipe": (rmax <= 724) & (x >= 700) & (x <= 723) & (mq < 10),
    "p3edge": (rmax <= 724) & (x >= 605) & (x <= 615) & (mq < 10),
    "470-600 Q<5": (x >= 470) & (x < 600) & (mq < 5),
}
for k, m in G.items():
    others = np.delete(Qe[m], 4, axis=1).max(1)
    marg = Qe[m, 4] - others
    print(f"{k:12s} n={m.sum():5d}  R+A+B wins {np.mean(marg > 0):.3f}  margin Rab-best_other: min {marg.min():6.2f} p5 {np.percentile(marg,5):6.2f} "
          f"p50 {np.median(marg):6.2f}  | base margin p50 {np.median(Qb[m,4]-np.delete(Qb[m],4,axis=1).max(1)):6.2f}")
