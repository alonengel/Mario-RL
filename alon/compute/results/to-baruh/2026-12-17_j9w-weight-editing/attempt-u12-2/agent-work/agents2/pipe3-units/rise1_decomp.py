"""RISE1 (first decision after a take-off in the gap, x 675..687): holds vs releases. Mean unit contributions to
D = Q[R+A+B] - Q[noop] and to Da = Q[a] - Q[noop] (current network), sorted by the hold-release difference."""
import numpy as np

from common import NETS, SHORT, load_call, load_net, pre

w = load_net(NETS[2])
W9, b9 = w["9.weight"], w["9.bias"]
holds = [(2, 9, 80), (2, 10, 132), (2, 20, 99), (2, 2, 121), (0, 22, 137)]
rels = [(2, 1, 78), (2, 13, 75), (2, 8, 84), (2, 22, 101), (2, 26, 135), (0, 23, 81)]
D = {c: load_call(c) for c in (0, 2)}


def H(lst):
    out = []
    for c, e, s in lst:
        d = D[c]
        i = np.flatnonzero((d["episode"] == e) & (d["step"] == s))[0]
        out.append(np.maximum(pre(w, d["feat"][i:i + 1])[0], 0))
    return np.array(out)


Hh, Hr = H(holds), H(rels)
for name, a in (("R+A+B", 4), ("A", 5)):
    coef = W9[a] - W9[0]
    ch, cr = Hh @ coef + b9[a] - b9[0], Hr @ coef + b9[a] - b9[0]
    print(f"Q[{name}]-Q[noop]: holds {np.round(ch, 2)}  releases {np.round(cr, 2)}")
    diff = (Hh.mean(0) - Hr.mean(0)) * coef
    o = np.argsort(-np.abs(diff))[:10]
    print("   largest unit contributions to (holds - releases): " + ", ".join(
        f"{u}:{diff[u]:+.2f} (act {Hh[:, u].mean():.1f} vs {Hr[:, u].mean():.1f})" for u in o))
