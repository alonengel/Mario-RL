import sys
import numpy as np
src, out, delta = sys.argv[1], sys.argv[2], float(sys.argv[3])
w = dict(np.load(src))
u = 374
w["9.weight"][0, u] += np.float32(-delta / 2)
w["9.weight"][1, u] += np.float32(delta / 2)
np.savez(out, **w)
print("u374 W9 now", w["9.weight"][:, u], "d =", w["9.weight"][1, u] - w["9.weight"][0, u])
