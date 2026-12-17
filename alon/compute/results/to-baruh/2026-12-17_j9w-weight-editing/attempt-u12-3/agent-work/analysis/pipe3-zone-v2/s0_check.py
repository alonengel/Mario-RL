"""Sanity checks: trace shapes, weights diff, exact hidden for call 1 (and call 0), reproduce recorded Q."""
import numpy as np

from p3c import ROOT, NAMES, load_trace, weights, exact_hidden

for call in (0, 1):
    t, res = load_trace(call)
    print("call", call, {k: (v.shape, v.dtype) for k, v in t.items()})
    rows, h, q = exact_hidden(call)
    err = np.abs(q - t["q"][rows]).max()
    agree = (q.argmax(1) == t["q"][rows].argmax(1)).mean()
    print(f"  exact rows {len(rows)}  max|q-rec| {err:.2e}  argmax agree {agree:.4f}")
    herr = np.abs(h - t["hidden"][rows].astype(np.float32)).max()
    print(f"  max|h-rec(float16)| {herr:.3f}")
w0, w1 = weights(0), weights(1)
for k in w0:
    d = np.flatnonzero((w0[k] != w1[k]).ravel())
    if len(d):
        print(k, "changed", len(d), [(np.unravel_index(i, w0[k].shape), float(w0[k].ravel()[i]), float(w1[k].ravel()[i])) for i in d])
z = np.load(ROOT / "work/cache/feat_001.npz")
print("feat_001", z["rows"].shape, z["feat"].shape, z["feat"].dtype)
