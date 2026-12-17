import numpy as np, sys
sys.path.insert(0, "work")
from gate2_eval import make2, parse

out = sys.argv[1]
w = make2(float(sys.argv[2]), parse(sys.argv[3]), float(sys.argv[4]), parse(sys.argv[5]))
for k in w:
    assert w[k].dtype == np.float32
np.savez(out, **w)
print("saved", out)
