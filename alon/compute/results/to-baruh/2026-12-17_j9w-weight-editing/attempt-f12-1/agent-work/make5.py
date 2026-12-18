import numpy as np, sys
base = dict(np.load("base.npz"))
w = dict(np.load("work/try4.npz"))
K, c = float(sys.argv[1]), float(sys.argv[2]); dst = sys.argv[3]
w["9.weight"][2, 463] = np.float32(float(base["9.weight"][2,463]) + K)        # standing / just taken off: prefer right+A
w["9.weight"][2, 349] = np.float32(float(base["9.weight"][2,349]) - K*c)      # arriving from the air: right+A loses K*c*s
np.savez(dst, **w)
print("saved", dst, "| W9[2,463] =", w["9.weight"][2,463], "| W9[2,349] =", w["9.weight"][2,349])
