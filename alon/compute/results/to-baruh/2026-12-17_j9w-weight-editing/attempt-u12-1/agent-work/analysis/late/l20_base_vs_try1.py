"""Do the step-1 edits (E1, C1) change any decision in the late level? Exact forward of base.npz vs work/try1.npz on all
valid rows with x >= 940 in both calls; prints the changed decisions.
Usage: python work/analysis/late/l20_base_vs_try1.py"""
import numpy as np
from latelib import load, load_weights, qh, obs_for, short, ROOT, HERE

wb = load_weights(ROOT / "base.npz")
for call in (0, 1):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    r = c["rows"]
    m = tr["x_before"][r] >= 940
    rows = r[m]
    qb, hb = qh(wb, obs_for(tr, rows))
    q1 = c["q"][m]
    gb, g1 = qb.argmax(1), q1.argmax(1)
    ch = np.flatnonzero(gb != g1)
    print(f"call {call}: {len(rows)} late rows, {len(ch)} greedy changes base -> try1; unit 0 active in "
          f"{(c['h'][m][:, 0] > 0).sum()} rows (max {c['h'][m][:, 0].max():.2f})")
    for j in ch:
        i = rows[j]
        print(f"   ep {tr['episode'][i]} s {tr['step'][i]} x {tr['x_before'][i]}: base {short(gb[j])} -> try1 {short(g1[j])}")
