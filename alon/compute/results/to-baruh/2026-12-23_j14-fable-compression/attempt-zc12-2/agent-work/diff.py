"""Compare two designed networks on all recorded decisions (forward() only): scroll bins where they differ."""
import sys
import numpy as np
sys.path.insert(0, 'work'); sys.path.insert(0, '.')
from placetab import load_calls
n1, n2 = sys.argv[1], sys.argv[2]
step = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
thr = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
d = load_calls(list(range(14)))
def acts(net):
    w = dict(np.load(net)); c = d['c'].astype(np.float32)
    h1 = np.maximum(c @ w['1.weight'].T + w['1.bias'], 0); h2 = np.maximum(h1 @ w['3.weight'].T + w['3.bias'], 0)
    return (h2 @ w['5.weight'].T + w['5.bias']).argmax(1) == 4
A1, A2 = acts(n1), acts(n2); s = d['s']
print('rows that differ:', int((A1 != A2).sum()), 'of', len(s))
for a in np.arange(0, 3200, step):
    m = (s >= a) & (s < a + step)
    if m.sum() >= 8 and abs(A1[m].mean() - A2[m].mean()) > thr:
        print(f"  scroll {a:.0f}-{a + step:.0f} rows {int(m.sum())} A {A1[m].mean():.2f} -> {A2[m].mean():.2f}")
