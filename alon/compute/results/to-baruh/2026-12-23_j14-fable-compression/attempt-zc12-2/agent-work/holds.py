"""Check of a designed network on recorded passes (forward() only): for every recorded game that ran through
[s0, s1] at full speed, how many decisions in that stretch would the network press A, and where the first one is."""
import sys
import numpy as np
from collections import Counter
sys.path.insert(0, 'work'); sys.path.insert(0, '.')
from placetab import load_calls
net, s0, s1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
w = dict(np.load(net))
d = load_calls(list(range(14)))
c = d['c'].astype(np.float32)
h1 = np.maximum(c @ w['1.weight'].T + w['1.bias'], 0); h2 = np.maximum(h1 @ w['3.weight'].T + w['3.bias'], 0)
A = (h2 @ w['5.weight'].T + w['5.bias']).argmax(1) == 4
cnt = Counter(); first = []; ex = []
for g in np.unique(d['game']):
    idx = np.flatnonzero((d['game'] == g) & (d['s'] >= s0) & (d['s'] < s1))
    if len(idx) < 3:
        continue
    ds = np.diff(d['s'][idx])
    if ds.min() < 10 or ds.max() > 14 or d['s'][idx[0]] > s0 + 13 or d['s'][idx[-1]] < s1 - 13:
        continue                                   # only clean passes at 12 px per decision
    n = int(A[idx].sum())
    cnt[n] += 1
    if n:
        k = idx[A[idx]][0]
        first.append((d['s'][k], d['x'][k], n))
    elif len(ex) < 6:
        ex.append((int(g), np.round(d['s'][idx], 1).tolist()))
print('passes', sum(cnt.values()), 'decisions with A per pass:', dict(sorted(cnt.items())))
f = np.array(first)
if len(f):
    print('first A: scroll min %.1f  5%% %.1f  median %.1f  95%% %.1f  max %.1f' % (f[:, 0].min(), *np.percentile(f[:, 0], [5, 50, 95]), f[:, 0].max()))
    for n in sorted(set(f[:, 2].astype(int))):
        m = f[:, 2] == n
        print('   %d decisions: %d passes, first A at scroll %.1f .. %.1f' % (n, m.sum(), f[m, 0].min(), f[m, 0].max()))
print('passes without A:', ex)
