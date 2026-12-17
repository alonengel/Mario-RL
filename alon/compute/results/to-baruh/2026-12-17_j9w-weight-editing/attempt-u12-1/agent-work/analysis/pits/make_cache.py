"""Exact offline cache for both calls: for every valid row (4 recorded pictures), the step-1 network's Q (12) and
hidden (512), the conv features' projections = pre-activations of all 512 Linear-7 units (so thresholded copies can be
evaluated exactly), plus row bookkeeping. Checks that Q matches the recorded Q of call 1 (same network) and that
units 1..511 match the recorded hidden of call 0 (base network; only unit 0 differs).
Writes cache_CALL.npz (float32 pre-activations). Usage: python make_cache.py"""
import numpy as np
from pitlib import load, valid_rows, obs_for, features, load_weights, TRY1, HERE

w = load_weights(TRY1)
W7, b7 = w["7.weight"].astype(np.float64), w["7.bias"].astype(np.float64)
W9, b9 = w["9.weight"].astype(np.float64), w["9.bias"].astype(np.float64)
for call in (0, 1):
    res, tr, z = load(call)
    rows = valid_rows(tr)
    F = features(w, obs_for(tr, rows)).astype(np.float64)
    pre = F @ W7.T + b7
    h = np.maximum(pre, 0)
    Q = h @ W9.T + b9
    if call == 1:
        err = np.abs(Q - tr["q"][rows]).max()
        agree = (Q.argmax(1) == tr["q"][rows].argmax(1)).mean()
        print(f"call 1: max |Q - recorded| {err:.2e}, argmax agreement {agree:.4f}")
    else:
        err = np.abs(h[:, 1:] - tr["hidden"][rows][:, 1:].astype(np.float64)).max()
        print(f"call 0: max |hidden[1:] - recorded| {err:.3f} (float16 recording)")
    np.savez_compressed(HERE / f"cache_{call:03d}.npz", rows=rows, Q=Q.astype(np.float32), pre=pre.astype(np.float32))
    print("wrote", HERE / f"cache_{call:03d}.npz", len(rows), "rows")
