"""Trials: T1 = base + fall-release unit; T2 = step 1 (rise hold) + fall-release unit. Checks with forward() on recorded states."""
import numpy as np
from common import *
from edits import *
w0 = base()
free = free_units(w0)
print("free units:", len(free), free[:8])
u = free[0]
t1 = base(); add_fall_release(t1, u); save(t1, "work/t1.npz")
t2 = base(); add_rise_hold(t2); add_fall_release(t2, u); save(t2, "work/t2.npz")
# check on recorded states of call 1
t, r = load_trace(1)
s, valid = stacks(t)
idx = np.flatnonzero(valid)[:3000]
q0, h0 = run(w0, s[idx]); q2, h2 = run(t2, s[idx])
print("unit", u, "base act max", h0[:, u].max(), "| new unit: frac active", (h2[:, u] > 0).mean(), "mean when active", h2[h2[:, u] > 0, u].mean())
other = np.delete(np.arange(512), u)
print("other hidden units unchanged:", np.abs(h0[:, other] - h2[:, other]).max())
print("non-A, non-(2,4) Q unchanged:", np.abs(q0[:, [0, 1, 3, 6, 8, 10, 11]] - q2[:, [0, 1, 3, 6, 8, 10, 11]]).max())
