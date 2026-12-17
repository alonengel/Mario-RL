import numpy as np, sys
sys.path.insert(0, "work")
from common import *

a, b = dict(np.load(sys.argv[1])), dict(np.load(sys.argv[2]))
diff, n, maxdq = 0, 0, 0.0
for call in ("000", "001", "002"):
    F = np.load(f"work/F_{call}.npy")
    ok = np.load(f"work/ok_{call}.npy")
    Qa, _ = head(a, F[ok])
    Qb, _ = head(b, F[ok])
    diff += int((Qa.argmax(1) != Qb.argmax(1)).sum())
    n += int(ok.sum())
    maxdq = max(maxdq, float(np.abs(Qa - Qb).max()))
print(f"argmax differs in {diff} of {n} recorded states; max |dQ| = {maxdq:.5f}")
