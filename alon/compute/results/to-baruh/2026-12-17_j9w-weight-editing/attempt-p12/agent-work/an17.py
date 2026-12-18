import numpy as np, sys
sys.path.insert(0, "work")
from feat import head
t = np.load("log/calls/000/trace.npz"); w = dict(np.load("base.npz"))
X = np.load("work/X_000.npy")
ep = t["episode"]; st = t["step"]; x = t["x_before"]; a = t["action"]
q, h, pre = head(w, X)
u = int(sys.argv[1]); thr = float(sys.argv[2])
last = {e: st[ep == e].max() for e in np.unique(ep)}
on = h[:, u] > thr
print(f"u{u} > {thr}: {on.sum()} states")
# group into runs
i = 0; idx = np.flatnonzero(on)
runs = []
for j in idx:
    if runs and ep[j] == runs[-1][0] and st[j] <= runs[-1][2] + 2: runs[-1][2] = st[j]; runs[-1][3].append(j)
    else: runs.append([ep[j], st[j], st[j], [j]])
for e, s0, s1, js in runs:
    print(f"ep{e:2d} steps {s0:4d}-{s1:4d} x {x[js[0]]:4d}-{x[js[-1]]:4d} h max {h[js, u].max():5.1f} maxQ {q[js].max(1).min():6.1f}..{q[js].max(1).max():6.1f} acts {''.join(str(v)+',' for v in a[js][:12])} steps to episode end {last[e] - s1}")
