"""Compare two designed networks on recorded decisions (forward() only): fraction A per scroll bin."""
import sys
import numpy as np
sys.path.insert(0, 'work'); sys.path.insert(0, '.')
from placetab import load_calls
n1, n2 = sys.argv[1], sys.argv[2]
edges = [float(v) for v in sys.argv[3:]]
d = load_calls(list(range(11)))
def acts(net, m):
    w = dict(np.load(net))
    c = d['c'][m].astype(np.float32)
    h1 = np.maximum(c @ w['1.weight'].T + w['1.bias'], 0); h2 = np.maximum(h1 @ w['3.weight'].T + w['3.bias'], 0)
    q = h2 @ w['5.weight'].T + w['5.bias']
    return q.argmax(1) == 4
for a, b in zip(edges[:-1], edges[1:]):
    m = (d['s'] >= a) & (d['s'] < b)
    if m.sum():
        print(f"scroll {a:.0f}-{b:.0f} rows {int(m.sum()):5d}  A: {acts(n1, m).mean():.2f} -> {acts(n2, m).mean():.2f}   x median {np.median(d['x'][m]):.0f}")
