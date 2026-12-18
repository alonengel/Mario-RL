"""Where is the value estimate (max Q) in a middle band, and what is chosen there?  a19 CALL"""
import sys
import numpy as np
from lib import load_call, episodes, ACT

np.set_printoptions(precision=2, suppress=True, linewidth=220)
call = int(sys.argv[1])
tr, res = load_call(call)
x, a, q, ep = tr["x_before"].astype(int), tr["action"], tr["q"].astype(float), tr["episode"]
qm = q.max(1)
isA = np.isin(q.argmax(1), [2, 4, 5, 7, 9])
edges = [-50, 0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 200]
print("Qmax bin: n, fraction where the greedy action holds A")
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (qm >= lo) & (qm < hi)
    print(f"  [{lo:4d},{hi:4d}): n={m.sum():5d}  A-fraction {isA[m].mean() if m.sum() else 0:.2f}")
# time course of Qmax in the last 12 decisions of every episode
print("\nlast 12 decisions of each episode: x:Qmax:action")
for (e, sl), r in zip(episodes(tr), res["episodes"]):
    xs, qs, as_ = x[sl], qm[sl], q[sl].argmax(1)
    print(f"ep {e:2d} {r['end'][:4]} max_x {r['max_x']:4d}: " + " ".join(f"{xs[i]}:{qs[i]:.0f}:{ACT[as_[i]]}" for i in range(max(0, len(xs) - 12), len(xs))))
