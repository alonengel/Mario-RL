"""Step 2: three mild 'calm' units on top of the step-1 network.  python work/build2.py OUT.npz [ga gb ge]"""
import sys
import numpy as np
sys.path.insert(0, "work")
from build import set_unit, copy

out = sys.argv[1]
ga, gb, ge = (float(v) for v in sys.argv[2:5]) if len(sys.argv) > 4 else (2.0, 8.0, 4.0)
w = copy(dict(np.load("log/steps/01/network.npz")))
# (a) unit 76: a tall pipe is just behind / under Mario (its left edge at picture columns ~18..35)
set_unit(w, 76, {(60, 5, 1): 1.0, (22, 5, 1): 1.0, (22, 5, 2): 1.0, (36, 4, 5): -2.0, (36, 4, 6): -2.0}, 0.0, -ga)
# (b) unit 285: a pit is just behind Mario (gap left edge at picture columns ~9..20)
set_unit(w, 285, {(43, 6, 0): 1.0}, 0.0, -gb)
# (e) unit 418: a 3-block pipe is still far ahead (left edge at columns ~63..71); 4-block pipes cancel via channel 3
set_unit(w, 418, {(60, 5, 6): 1.0, (3, 4, 6): -2.0}, 0.0, -ge)
np.savez(out, **w)
print("saved", out, "gains", ga, gb, ge)
