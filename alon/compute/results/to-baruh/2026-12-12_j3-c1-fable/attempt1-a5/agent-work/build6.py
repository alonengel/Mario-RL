"""Candidate on top of the step-5 network: hold booster for the first-goomba jump.
python work/build6.py OUT.npz [a51] [a52] [bias] [gain]"""
import sys
import numpy as np
sys.path.insert(0, "work")
from build import set_unit, copy

out = sys.argv[1]
a51 = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
a52 = float(sys.argv[3]) if len(sys.argv) > 3 else 1.7
bias = float(sys.argv[4]) if len(sys.argv) > 4 else -1.2
gain = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
w = copy(dict(np.load("log/steps/05/network.npz")))
# unit 238 (was dead): both landmark features of the place x ~250..280 (first ?-block overhead, goomba ahead)
set_unit(w, 238, {(51, 3, 6): a51, (52, 6, 1): a52}, bias, gain)
np.savez(out, **w)
print("saved", out, a51, a52, bias, gain)
