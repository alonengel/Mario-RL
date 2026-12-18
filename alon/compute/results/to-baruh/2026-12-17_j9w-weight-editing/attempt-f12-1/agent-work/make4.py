import numpy as np, sys
base = dict(np.load("base.npz"))
w = dict(np.load("work/try3.npz"))
knee, c = float(sys.argv[1]), float(sys.argv[2]); dst = sys.argv[3]
w["7.bias"][3] = np.float32(float(base["7.bias"][122]) - knee)                       # unit 3 = "very close": p122 - knee
w["9.weight"][2, 349] = np.float32(float(base["9.weight"][2,349]) - 0.45*c)           # arrival release: right+A loses 0.45*c*s
np.savez(dst, **w)
print("saved", dst, "| b7[3] =", w["7.bias"][3], "| W9[2,349] =", w["9.weight"][2,349])
