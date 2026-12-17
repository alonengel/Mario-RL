"""Check that the reserved units 12 and 13 are dead (pre-activation < 0) on every valid row of calls 0-4 under step 3,
and show their current 9.weight columns. Usage: python p19_deadcheck.py"""
import numpy as np

from p1lib import CALLS, cache, load_weights, TRY3

w = load_weights(TRY3)
for u in (12, 13):
    mx = max(cache(c)["pre"][:, u].max() for c in CALLS)
    print(f"unit {u}: max pre-activation over calls 0-4 = {mx:.3f}; 7.bias {w['7.bias'][u]:.4f}; "
          f"|9.weight col| max {np.abs(w['9.weight'][:, u]).max():.4f}")
for u in (227,):
    print(f"unit {u}: 7.bias {w['7.bias'][u]:.4f}; 9.weight column " +
          " ".join(f"{v:+.3f}" for v in w["9.weight"][:, u]))
