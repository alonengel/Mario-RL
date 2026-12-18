import numpy as np, sys
sys.path.insert(0, "work")
from feat import head
from sim1 import CATS, X, base, t, valid, dx3
w = dict(np.load(sys.argv[1]))
q0, h0, _ = head(base, X); q1, h1, _ = head(w, X)
a0, a1 = q0.argmax(1), q1.argmax(1)
for k in ("fast(>=30)", "mid(15..30)", "slow(2<dx3<15)"):
    m = CATS[k]
    C = np.zeros((12, 12), int)
    np.add.at(C, (a0[m], a1[m]), 1)
    print(k, "rows = old action, cols = new action")
    print(C)
    ch = m & (a0 != a1)
    # how strongly did the base net prefer its old action over the new one, in changed states
    d = q0[ch, a0[ch]] - q0[ch, a1[ch]]
    print("  base-net margin of old over new action in changed states: p25/p50/p75/p90", np.percentile(d, [25, 50, 75, 90]).round(2), " base maxQ p10/p50:", np.percentile(q0[ch].max(1), [10, 50]).round(1))
