"""Step 4 candidate = step 3 + amplify the output weights of the two 'obstacle close ahead -> jump' units 375, 376
by factor F (difference W9[1]-W9[0] scaled; sum kept)."""
import sys
import numpy as np
src, out, F = sys.argv[1], sys.argv[2], float(sys.argv[3])
w = dict(np.load(src))
for u in (375, 376):
    d = float(w["9.weight"][1, u] - w["9.weight"][0, u])
    delta = (F - 1.0) * d
    w["9.weight"][1, u] += np.float32(delta / 2)
    w["9.weight"][0, u] -= np.float32(delta / 2)
    print(f"u{u}: d {d:+.3f} -> {float(w['9.weight'][1, u] - w['9.weight'][0, u]):+.3f}")
np.savez(out, **w)
