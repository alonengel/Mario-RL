"""Short-hop RISE1 decisions (want: keep A) vs walk-off / pre-landing releases with high unit 153 (want: release).
Lists units whose ranges do not overlap between the two groups (for understanding only; the groups are tiny)."""
import numpy as np

from common import NETS, load_call, load_net, pre

w = load_net(NETS[2])
hop = [(2, 1, 78), (2, 13, 75), (2, 8, 84), (2, 22, 101), (2, 26, 135), (0, 23, 81)]
keep = [(2, 9, 80), (2, 10, 132), (2, 20, 99), (2, 2, 121), (0, 22, 137), (0, 10, 300), (0, 24, 78), (2, 15, 72),
        (0, 17, 87)]
rel = [(0, 10, 298), (0, 20, 103), (0, 22, 135), (0, 6, 194), (0, 26, 163), (2, 25, 68)]
D = {c: load_call(c) for c in (0, 2)}


def acts(lst):
    out = []
    for c, e, s in lst:
        d = D[c]
        i = np.flatnonzero((d["episode"] == e) & (d["step"] == s))[0]
        out.append(pre(w, d["feat"][i:i + 1])[0])
    return np.array(out)


A = np.vstack([acts(hop), acts(keep)])  # all RISE1 decisions in x 666..689 (want A)
B = acts(rel)
print(f"want-A RISE1 n={len(A)}, want-release FALL n={len(B)}")
res = []
for u in range(512):
    a, b = A[:, u], B[:, u]
    gap1 = a.min() - b.max()
    gap2 = b.min() - a.max()
    g = max(gap1, gap2)
    res.append((g, u, a.min(), a.max(), b.min(), b.max()))
res.sort(reverse=True)
for g, u, a0, a1, b0, b1 in res[:10]:
    print(f"unit {u:3d}: separation {g:+6.2f}  RISE1 z in [{a0:6.2f},{a1:6.2f}]  releases z in [{b0:6.2f},{b1:6.2f}]")
