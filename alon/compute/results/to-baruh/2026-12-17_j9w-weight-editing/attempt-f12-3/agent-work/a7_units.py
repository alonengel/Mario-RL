"""Overview of hidden-unit activity in a trace."""
import sys
import numpy as np
from lib import load_call, load_w, episodes, ACT

np.set_printoptions(precision=2, suppress=True, linewidth=220)
call = int(sys.argv[1])
tr, res = load_call(call)
w = load_w()
W9 = w["9.weight"].astype(np.float64)
W9c = W9 - W9.mean(0, keepdims=True)
h = tr["hidden"].astype(np.float64)
x = tr["x_before"].astype(int)
n = len(x)
nxt = np.zeros(n, int)
for e, sl in episodes(tr):
    xs = x[sl]
    L = len(xs)
    nxt[sl] = [xs[min(L - 1, i + 20)] - xs[i] for i in range(L)]
stall = np.abs(nxt) < 12
act = (h > 0)
print("units active per decision: mean %.1f min %d max %d" % (act.sum(1).mean(), act.sum(1).min(), act.sum(1).max()))
print("  in stalled: %.1f, in progress: %.1f" % (act[stall].sum(1).mean(), act[~stall].sum(1).mean()))
fa = act.mean(0)
print("units never active:", int((fa == 0).sum()), " active <1%:", int((fa < 0.01).sum()), " active >50%:", int((fa > 0.5).sum()))
# importance: mean |h| * spread of centered W9 column
imp = h.mean(0) * np.linalg.norm(W9c, axis=0)
o = np.argsort(-imp)
print("\nunit  fracActive  mean_h  mean_h(prog)  mean_h(stall)  max_h | centered W9 column (noop R R+A R+B R+A+B A L L+A L+B L+A+B down up)")
for u in o[:45]:
    print(f"{u:4d}  {fa[u]:.2f}  {h[:, u].mean():7.2f} {h[~stall, u].mean():7.2f} {h[stall, u].mean():7.2f} {h[:, u].max():7.1f} |", W9c[:, u])
