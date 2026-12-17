"""Build the gated network: never-active unit DEAD becomes ReLU(sum of the 5 blocked units' pre-activations - T);
its W9 column gets the right-move bonuses; nothing else changes."""
import numpy as np, sys
sys.path.insert(0, "work")
from gate_eval import make, U, DEAD

out = sys.argv[1]
T = float(sys.argv[2])
coefs = dict()
for item in sys.argv[3].split(","):
    k, v = item.split(":")
    coefs[int(k)] = float(v)
w = make(T, coefs)
for k in w:
    assert w[k].dtype == np.float32
np.savez(out, **w)
print("saved", out)
