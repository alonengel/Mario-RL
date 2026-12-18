"""Q gaps between the chosen action and the best 'right' action, split by context."""
import sys
import numpy as np
from lib import load_call, episodes, ACT

np.set_printoptions(precision=2, suppress=True, linewidth=220)
call = int(sys.argv[1])
tr, res = load_call(call)
x, a, rnd, q, ep = tr["x_before"].astype(int), tr["action"], tr["random"], tr["q"].astype(np.float64), tr["episode"]
n = len(x)
# progress over the next 20 decisions (within the episode)
nxt = np.full(n, -999)
for e, sl in episodes(tr):
    xs = x[sl]
    L = len(xs)
    f = np.array([xs[min(L - 1, i + 20)] - xs[i] for i in range(L)])
    nxt[sl] = f
best = q.argmax(1)
bestR = q[:, 1:5].max(1)
argR = q[:, 1:5].argmax(1) + 1
gap = q.max(1) - bestR  # 0 if a right action is best
print("fraction of decisions where best is right-action:", (gap == 0).mean())
qs = [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
print("Q spread (max-min) quantiles:", np.quantile(q.max(1) - q.min(1), qs))
print("Q top1-top2 quantiles:", np.quantile(np.sort(q, 1)[:, -1] - np.sort(q, 1)[:, -2], qs))
stall = np.abs(nxt) < 12
print("stalled decisions (|dx over next 20| < 12):", stall.sum(), "of", n)
for name, mask in (("progress", ~stall), ("stalled", stall)):
    print(f"\n== {name} ==")
    for act in range(12):
        m = mask & (best == act)
        if m.sum() == 0:
            continue
        g = gap[m]
        if act in (1, 2, 3, 4):
            print(f"{ACT[act]:6s} n={m.sum():5d}")
        else:
            print(f"{ACT[act]:6s} n={m.sum():5d} gap to best right: q10 {np.quantile(g,0.1):.2f} q25 {np.quantile(g,0.25):.2f} med {np.median(g):.2f} q75 {np.quantile(g,0.75):.2f} q90 {np.quantile(g,0.9):.2f} max {g.max():.2f} | best right would be:",
                  {ACT[k]: int((argR[m] == k).sum()) for k in range(1, 5)})
# per-action mean Q minus mean over actions
print("\nmean of (Q[a] - mean_a Q):", (q - q.mean(1, keepdims=True)).mean(0))
print("in stalled:", (q[stall] - q[stall].mean(1, keepdims=True)).mean(0))
print("in progress:", (q[~stall] - q[~stall].mean(1, keepdims=True)).mean(0))
