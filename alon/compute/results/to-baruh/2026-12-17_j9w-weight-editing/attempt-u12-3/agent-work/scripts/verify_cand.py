"""Independent check of a candidate network against base, on exact float32 hidden of call 000.
python verify_cand.py CAND.npz"""
import sys

import numpy as np

from common import NAMES, ROOT, load_trace, load_weights

cand = load_weights(sys.argv[1])
base = load_weights(ROOT / "base.npz")
for k in base:
    dif = np.flatnonzero(cand[k].ravel() != base[k].ravel())
    if dif.size:
        shp = base[k].shape
        for i in dif[:20]:
            idx = np.unravel_index(i, shp)
            print(f"{k}{list(idx)}: {base[k].ravel()[i]:+.4f} -> {cand[k].ravel()[i]:+.4f} ({cand[k].ravel()[i] - base[k].ravel()[i]:+.4f})")
        if dif.size > 20:
            print(f"  ... {dif.size} entries changed in {k}")
z = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
rows, h = z["rows"], z["h"].astype(np.float64)
t, _ = load_trace(0)
qb = h @ base["9.weight"].T.astype(np.float64) + base["9.bias"]
qc = h @ cand["9.weight"].T.astype(np.float64) + cand["9.bias"]
if any((cand[k] != base[k]).any() for k in ("7.weight", "7.bias")):
    print("NOTE: Linear 7 changed; recomputing hidden from cached features")
    from common import cached_features
    r2, f = cached_features(0)
    assert (r2 == rows).all()
    hc = np.maximum(f.astype(np.float32) @ cand["7.weight"].T + cand["7.bias"], 0).astype(np.float64)
    qc = hc @ cand["9.weight"].T.astype(np.float64) + cand["9.bias"]
ab, ac = qb.argmax(1), qc.argmax(1)
qmax = qb.max(1)
ch = ab != ac
x = t["x_before"][rows]
ep = t["episode"][rows]
print(f"changed {ch.sum()}/{len(rows)}")
for name, s in (("LOW", qmax <= 5), ("MID", (qmax > 5) & (qmax <= 50)), ("HIGH", qmax > 50)):
    print(f"  {name}: {ch[s].sum()}/{s.sum()}")
print("new action histogram:", {NAMES[a]: int((ac == a).sum()) for a in range(12) if (ac == a).any()})
print("changed rows with Qmax>20:")
for j in np.flatnonzero(ch & (qmax > 20)):
    print(f"  ep {ep[j]:2d} x {x[j]:4d} {NAMES[ab[j]]:6s}->{NAMES[ac[j]]:6s} old gap {qb[j, ab[j]] - qb[j, ac[j]]:5.2f} Qmax {qmax[j]:6.1f}")
