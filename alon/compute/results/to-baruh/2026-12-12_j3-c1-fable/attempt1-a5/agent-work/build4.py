"""Step 4 on top of the step-3 network.  python work/build4.py OUT.npz [w4] [w602]"""
import sys
import numpy as np
sys.path.insert(0, "work")
from build import set_unit, copy

out = sys.argv[1]
w4 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
w602 = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
w = copy(dict(np.load("log/steps/03/network.npz")))
# (b) unit 285 "a pit is just behind Mario": add ch4[6,0], the last sliver of the gap at the left screen edge.
#     It stays on about two decisions longer than ch43[6,0] and switches off sharply (x ~1481 after pit 2).
set_unit(w, 285, {(43, 6, 0): 1.0, (4, 6, 0): w4}, 0.0, -8.0)
# (a) unit 76 "tall pipe behind / under Mario": add ch60[5,2] (pipe left edge at columns ~28..39),
#     so the calm zone starts a little earlier on the pipe top.
set_unit(w, 76, {(60, 5, 1): 1.0, (22, 5, 1): 1.0, (22, 5, 2): 1.0, (60, 5, 0): 2.8, (60, 5, 2): w602,
                 (36, 4, 5): -2.0, (36, 4, 6): -2.0}, 0.0, -2.0)
np.savez(out, **w)
print("saved", out, "w4", w4, "w602", w602)
