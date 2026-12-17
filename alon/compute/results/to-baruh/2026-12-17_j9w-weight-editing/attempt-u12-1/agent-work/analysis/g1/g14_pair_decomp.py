"""Statistics only. Decompose Q[a] - Q[b] (try1) into unit contributions for a list of (call, episode, step) rows and print
the units whose contributions differ most between two groups of rows.
Usage: python work/analysis/g1/g14_pair_decomp.py A B "c:e:s,c:e:s" "c:e:s,..."   (A, B = action ids)"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g1lib import load_call_data, try1, SH  # noqa: E402

a, b = int(sys.argv[1]), int(sys.argv[2])
groups = [sys.argv[3], sys.argv[4]]
w = try1()
W9 = w["9.weight"].astype(np.float64)
dd = {c: load_call_data(c) for c in (0, 1)}
C = []
H = []
for gs in groups:
    cs, hs = [], []
    for spec in gs.split(","):
        c, e, s = (int(v) for v in spec.split(":"))
        d = dd[c]
        i = np.flatnonzero((d["episode"] == e) & (d["step"] == s))[0]
        h = d["H1"][i].astype(np.float64)
        cs.append(h * (W9[a] - W9[b]))
        hs.append(h)
        q = d["Q1"][i]
        print(f"  c{c} ep {e} s {s} x {d['x_before'][i]}: Q[{SH[a]}]-Q[{SH[b]}] = {q[a]-q[b]:+.2f}  greedy {SH[q.argmax()]}")
    C.append(np.array(cs)); H.append(np.array(hs))
m0, m1 = C[0].mean(0), C[1].mean(0)
o = np.argsort(-np.abs(m0 - m1))
print(f" unit | contrib grp1 | contrib grp2 | diff | act grp1 | act grp2 | W9[{SH[a]}]-W9[{SH[b]}]")
for u in o[:15]:
    print(f" {u:4d} | {m0[u]:+7.2f} | {m1[u]:+7.2f} | {m0[u]-m1[u]:+6.2f} | {H[0][:, u].mean():6.2f} | {H[1][:, u].mean():6.2f} | {W9[a, u]-W9[b, u]:+.3f}")
