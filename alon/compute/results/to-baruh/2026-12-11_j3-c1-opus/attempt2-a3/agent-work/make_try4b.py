import sys
import numpy as np
src, out, F = sys.argv[1], sys.argv[2], float(sys.argv[3])
w = dict(np.load(src))
u = 375
d = float(w["9.weight"][1, u] - w["9.weight"][0, u]); delta = (F - 1.0) * d
w["9.weight"][1, u] += np.float32(delta / 2); w["9.weight"][0, u] -= np.float32(delta / 2)
print(f"u{u}: d {d:+.3f} -> {float(w['9.weight'][1, u] - w['9.weight'][0, u]):+.3f}")
np.savez(out, **w)
