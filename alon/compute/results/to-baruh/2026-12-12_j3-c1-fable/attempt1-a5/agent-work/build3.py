"""Step 3 on top of the step-2 network.  python work/build3.py OUT.npz"""
import sys
import numpy as np
sys.path.insert(0, "work")
from build import set_unit, copy

out = sys.argv[1]
w = copy(dict(np.load("log/steps/02/network.npz")))
# (a) unit 76, extended: tall pipe behind Mario.  New: grid col 0 of pipe channel 60 (pipe left edge at
#     picture columns ~15..20 = where Mario comes down after leaving the pipe), weight 2.8.
set_unit(w, 76, {(60, 5, 1): 1.0, (22, 5, 1): 1.0, (22, 5, 2): 1.0, (60, 5, 0): 2.8,
                 (36, 4, 5): -2.0, (36, 4, 6): -2.0}, 0.0, -2.0)
# (s) unit 319: stall breaker.  ch25[6,3] + ch8[5,4] are > 0 only while Mario walks on the spot against a wall;
#     they flicker with his walking animation.  Above 2.6 (the peaks) -> strong vote to release A.
set_unit(w, 319, {(25, 6, 3): 1.0, (8, 5, 4): 1.0}, -2.6, -20.0)
np.savez(out, **w)
print("saved", out)
