# Exploratory trial network (not a step): mostly right+A+B, with code-dependent releases of A and of B,
# so that the recorded games contain jumps of many heights, running and walking.
import numpy as np
w = dict(np.load("base.npz"))
s1 = np.array([1 if i % 2 == 0 else -1 for i in range(32)], np.float32)   # alternating signs
s2 = np.array([1 if i < 16 else -1 for i in range(32)], np.float32)       # first half + , second half -
w["1.bias"][0] = 1.0                      # constant unit
w["1.weight"][1] = s1; w["1.bias"][1] = -4.0   # "release A" trigger
w["1.weight"][2] = s2; w["1.bias"][2] = -4.0   # "release B" trigger
for i in range(3):
    w["3.weight"][i, i] = 1.0
w["5.weight"][4, 0] = 1.0     # default: right + A + B
w["5.weight"][3, 1] = 10.0    # right + B when trigger 1
w["5.weight"][2, 2] = 10.0    # right + A when trigger 2
for k in w: assert w[k].dtype == np.float32
np.savez("work/try0.npz", **w)
print("saved")
