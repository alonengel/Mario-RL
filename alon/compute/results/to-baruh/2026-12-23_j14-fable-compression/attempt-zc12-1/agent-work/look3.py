import sys, numpy as np
sys.path.insert(0, "work")
from util import *
np.set_printoptions(linewidth=260, suppress=True, precision=1)
t = load_trace(0)
loc = np.load("work/loc000.npy")
m = np.flatnonzero(t["episode"] == 20)
code = t["hidden"][m, :32]
print("step x feetrow | code")
for j in range(45, 100):
    i = m[j]
    print(t["step"][i], t["x_before"][i], t["action"][i], loc[i, 0], "|", code[j])
# lag-1 change of each dim relative to its std, during running on the ground vs stuck
d = np.abs(np.diff(code, axis=0))
print("mean |delta| per dim (ep 20):", d.mean(0))
