"""Face arrivals at pipe 3 in call 2 (first decisions at x 717..724 after moving): unit 177 (= relu(z349 - 9)) and
the A margin dA at decisions 1, 2, 3 after arrival vs the static decisions (4th and later) of the same wait."""
import numpy as np

from common import HAS_A, NETS, load_call, load_net, pre, qfrom

w = load_net(NETS[2])
d = load_call(2)
ep, st, x = d["episode"], d["step"], d["x_before"].astype(int)
allarr, allst = [], []
for e in np.unique(ep):
    m = np.flatnonzero(ep == e)
    k = 0
    while k < len(m):
        if 717 <= x[m[k]] <= 724 and (k == 0 or x[m[k - 1]] < 717):
            k1 = k
            while k1 + 1 < len(m) and 717 <= x[m[k1 + 1]] <= 724:
                k1 += 1
            if k1 - k + 1 >= 5:
                idx = m[k:k1 + 1]
                z = pre(w, d["feat"][idx])
                q = qfrom(w, z)
                u = np.maximum(z[:, 177], 0)
                dA = q[:, HAS_A].max(1) - q[:, ~HAS_A].max(1)
                print(f"ep {e:2d} s{st[idx[0]]}: 177 first 3 = {np.round(u[:3], 1)}, static min/med/max = "
                      f"{u[3:].min():.1f}/{np.median(u[3:]):.1f}/{u[3:].max():.1f};  dA first 3 = {np.round(dA[:3], 1)}, "
                      f"static min {dA[3:].min():.1f}")
                allarr.append(u[0]); allst.append(u[3:].min())
            k = k1 + 1
        else:
            k += 1
print(f"first-decision 177 range {min(allarr):.1f}..{max(allarr):.1f}; static minimum range {min(allst):.1f}..{max(allst):.1f}")
