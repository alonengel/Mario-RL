"""Step 5 on top of the step-4 network.  python work/build5.py OUT.npz [gain] [bias]"""
import sys
import numpy as np
sys.path.insert(0, "work")
from build import set_unit, copy

out = sys.argv[1]
gain = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
bias = float(sys.argv[3]) if len(sys.argv) > 3 else -1.5
w = copy(dict(np.load("log/steps/04/network.npz")))
# unit 48 (was dead): "Mario stands in the hollow between the first two staircases" -> jump and keep holding.
set_unit(w, 48, {(45, 5, 1): 1.0, (45, 5, 2): 1.0, (24, 3, 3): 1.0}, bias, gain)
np.savez(out, **w)
print("saved", out, "gain", gain, "bias", bias)
