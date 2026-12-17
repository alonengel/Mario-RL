"""Check that the reserved dead units 14 and 16 are 0 in every recorded row of calls 0-3 (try2 pre-activation max and the
recorded hidden activations), and that nothing else uses them (9.weight columns).
Usage: python work/analysis/critic/c23_dead_check.py"""
import numpy as np

from crlib import load, nets

w = nets()["try2"]
for u in (14, 16):
    mx = []
    hr = []
    for c in (0, 1, 2, 3):
        d = load(c, with_state=False)
        mx.append(float(d["pre2"][:, u].max()))
        hr.append(float(d["hid_rec"][:, u].max()))
    print(f"unit {u}: try2 pre max per call {np.round(mx, 2).tolist()}; recorded hidden max {hr}; "
          f"9.weight column abs sum {np.abs(w['9.weight'][:, u]).sum():.4f}")
