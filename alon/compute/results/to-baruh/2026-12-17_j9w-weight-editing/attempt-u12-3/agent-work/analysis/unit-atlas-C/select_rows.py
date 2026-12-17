"""Pick montage rows per unit: ~12 top-activating rows (diverse episodes / x) and ~6 weakly active rows.
Writes picks.json. Run from the packet folder."""
import json

import numpy as np

from alib import HERE, UNITS, load_all

d = load_all()
h, rows, ep, x = d["h"], d["rows"], d["ep"], d["x"]
rng = np.random.default_rng(0)
picks = {}
for u in UNITS:
    hu = h[rows, u]  # cached (reconstructible) rows only
    act = hu > 0
    vals = hu[act]
    p95, p80, p20 = np.percentile(vals, [95, 80, 20])
    order = np.argsort(-hu)
    chosen = []
    for thr, max_ep, min_dx in [(p95, 2, 40), (p95, 3, 16), (p80, 2, 40), (p80, 3, 16), (p80, 6, 6), (0, 99, 0)]:
        for i in order:
            if len(chosen) >= 12 or hu[i] < thr or hu[i] <= 0:
                break
            r = int(rows[i])
            if r in chosen:
                continue
            same = [c for c in chosen if ep[c] == ep[r]]
            if len(same) >= max_ep or any(abs(int(x[c]) - int(x[r])) < min_dx for c in same):
                continue
            chosen.append(r)
    # weak rows: active but in the lowest 20% of active values (and not float16 noise)
    cand = np.flatnonzero(act & (hu <= p20) & (hu > 0.02))
    cand = cand[rng.permutation(len(cand))]
    weak = []
    for max_ep, min_dx in [(1, 40), (2, 20), (99, 0)]:
        for i in cand:
            if len(weak) >= 6:
                break
            r = int(rows[i])
            if r in weak:
                continue
            same = [c for c in weak if ep[c] == ep[r]]
            if len(same) >= max_ep or any(abs(int(x[c]) - int(x[r])) < min_dx for c in same):
                continue
            weak.append(r)
    weak.sort(key=lambda r: -h[r, u])
    picks[u] = dict(top=chosen, weak=weak, p95=float(p95), p80=float(p80), p20=float(p20))
    print(u, "top h:", [round(float(h[r, u]), 1) for r in chosen], "eps", sorted(set(int(ep[r]) for r in chosen)),
          "| weak h:", [round(float(h[r, u]), 2) for r in weak])
(HERE / "picks.json").write_text(json.dumps(picks, indent=1))
