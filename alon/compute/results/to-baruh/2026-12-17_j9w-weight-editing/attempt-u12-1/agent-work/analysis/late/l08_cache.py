"""Cache exact forward() outputs of the step-1 network (work/try1.npz) for all valid rows of calls 0 and 1:
q (n,12), hidden (n,512), pre-activations of Linear 7 (n,512) and conv features (n,3136, float16).
Writes cache_CALL.npz in this folder.
Usage: python work/analysis/late/l08_cache.py"""
import numpy as np
from latelib import load, load_weights, valid_rows, obs_for, ROOT, HERE
from util import features

w1 = load_weights(ROOT / "work" / "try1.npz")
W7 = w1["7.weight"].astype(np.float32)
b7 = w1["7.bias"].astype(np.float32)
W9 = w1["9.weight"].astype(np.float32)
b9 = w1["9.bias"].astype(np.float32)
for call in (0, 1):
    res, tr, z = load(call)
    rows = valid_rows(tr)
    feats = []
    for s in range(0, len(rows), 2000):
        feats.append(features(w1, obs_for(tr, rows[s:s + 2000])))
    f = np.concatenate(feats)
    pre = f @ W7.T + b7
    h = np.maximum(pre, 0)
    q = h @ W9.T + b9
    # check against the recorded q for call 1 (recorded with try1) and argmax agreement
    if call == 1:
        err = np.abs(q - tr["q"][rows]).max()
        agree = (q.argmax(1) == tr["q"][rows].argmax(1)).mean()
        print(f"call 1 check: max |q - recorded| {err:.2e}, argmax agreement {agree:.4f}")
    np.savez_compressed(HERE / f"cache_{call:03d}.npz", rows=rows, q=q, h=h, pre=pre, feat=f.astype(np.float16))
    print(f"call {call}: {len(rows)} valid rows cached")
