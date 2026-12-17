"""Build the conv-feature cache for a call and check it against the recorded hidden activations.
python make_cache.py CALL"""
import sys

import numpy as np

from common import ROOT, cached_features, load_trace, load_weights

call = int(sys.argv[1])
rows, f = cached_features(call)
t, _ = load_trace(call)
w = load_weights(ROOT / "log" / "calls" / f"{call:03d}" / "weights.npz")
z = f.astype(np.float32) @ w["7.weight"].T + w["7.bias"]
h = np.maximum(z, 0)
err = np.abs(h - t["hidden"][rows].astype(np.float32))
print("cached", f.shape, "max |hidden err| %.3f (float16 storage)" % err.max())
