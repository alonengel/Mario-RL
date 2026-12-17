"""Per-decision table of episode segments: step, x, dx, height, action (*=random), Q-margins.
python seqtab.py CALL EP[,EP...] [XMIN XMAX] [--net N] [--max K]
cols: h = Mario feet height (px, tracker), dA = Q(best A action) - Q(best non-A action) under the chosen net
(default: the call's own recorded q)."""
import sys

import numpy as np

from common import HAS_A, ME, NETS, SHORT, load_call, load_net, pre, qfrom

args = [s for s in sys.argv[1:] if not s.startswith("--")]
opts = {sys.argv[k]: sys.argv[k + 1] for k in range(len(sys.argv) - 1) if sys.argv[k].startswith("--")}
c = int(args[0])
eps = [int(s) for s in args[1].split(",")]
xmin, xmax = (int(args[2]), int(args[3])) if len(args) > 3 else (540, 800)
kmax = int(opts.get("--max", 9999))
net = opts.get("--net")
d = load_call(c, feat=net is not None)
tr = np.load(ME / f"track{c:03d}.npz")
ep, st, x, a, rnd = d["episode"], d["step"], d["x_before"].astype(int), d["action"], d["random"]
if net is None:
    q = d["q"]
else:
    w = load_net(NETS[int(net)])
    q = qfrom(w, pre(w, d["feat"]))
for e in eps:
    print(f"== call {c} ep {e}")
    m = np.flatnonzero(ep == e)
    sel = [i for i in m if xmin <= x[i] <= xmax]
    if not sel:
        print("no rows")
        continue
    i0, i1 = sel[0], sel[-1]
    for n, i in enumerate(range(i0, i1 + 1)):
        if n >= kmax:
            break
        qa = q[i][HAS_A].max()
        qn = q[i][~HAS_A].max()
        o = np.argsort(q[i])[::-1]
        h = tr["height"][i]
        dx = x[i] - x[i - 1] if i > m[0] else 0
        print(f"{st[i]:4d} x{x[i]:5d} dx{dx:+3d} h{h:6.1f} {SHORT[a[i]]:>4s}{'*' if rnd[i] else ' '} maxQ{q[i].max():6.1f}"
              f" dA{qa - qn:+6.2f}  top {SHORT[o[0]]}/{SHORT[o[1]]} gap {q[i][o[0]] - q[i][o[1]]:.2f}")
