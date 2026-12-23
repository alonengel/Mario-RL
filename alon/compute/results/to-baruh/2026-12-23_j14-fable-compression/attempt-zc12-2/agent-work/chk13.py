"""Check of a designed network on recorded decisions: fraction A per 2 px of scroll in a range (forward() only)."""
import sys
import numpy as np
sys.path.insert(0, "work"); sys.path.insert(0, ".")
from placetab import load_calls
net, a, b = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
step = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
w = dict(np.load(net))
d = load_calls(list(range(11)))
m = (d["s"] >= a) & (d["s"] < b)
c, s, x = d["c"][m].astype(np.float32), d["s"][m], d["x"][m]
h1 = np.maximum(c @ w["1.weight"].T + w["1.bias"], 0)
h2 = np.maximum(h1 @ w["3.weight"].T + w["3.bias"], 0)
q = h2 @ w["5.weight"].T + w["5.bias"]
A = q.argmax(1) == 4
for s0 in np.arange(a, b, step):
    k = (s >= s0) & (s < s0 + step)
    if k.sum():
        print(f"scroll {s0:6.0f}-{s0 + step:6.0f} rows {int(k.sum()):5d} A {A[k].mean():.2f}  x median {np.median(x[k]):.0f}")
