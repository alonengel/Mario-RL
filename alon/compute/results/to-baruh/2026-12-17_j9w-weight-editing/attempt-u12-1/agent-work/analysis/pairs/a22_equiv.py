"""Check that two candidate files give the same Q on every recorded observation of calls 0-3 (exact forward()).
Usage: python work/analysis/pairs/a22_equiv.py FILE1.npz FILE2.npz"""
import sys
import numpy as np
from pairlib import load, load_weights, qh, obs_for, ROOT, HERE

w1, w2 = load_weights(ROOT / sys.argv[1]), load_weights(ROOT / sys.argv[2])
for call in range(4):
    res, tr, z = load(call)
    rows = dict(np.load(HERE / f"cache_{call:03d}.npz"))["rows"]
    obs = obs_for(tr, rows)
    q1, _ = qh(w1, obs)
    q2, _ = qh(w2, obs)
    print(f"call {call}: max |dQ| {np.abs(q1 - q2).max():.2e}, argmax differs in {(q1.argmax(1) != q2.argmax(1)).sum()} rows")
