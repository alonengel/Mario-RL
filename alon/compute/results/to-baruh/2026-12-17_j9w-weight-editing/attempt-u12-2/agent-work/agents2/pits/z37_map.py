"""Unit 37 (s2 pre-activation) at pit 1 / pit 2 as a function of the pit edge column p and Mario's screen column."""
from pathlib import Path

import numpy as np

from common import feats, net, pre

HERE = Path(__file__).resolve().parent
w = net("s2")
D = np.load(HERE / "data.npz")
Z = {c: pre(w, feats(c)[0])[:, 37] for c in (0, 1, 2)}
z = np.array([Z[c][i] for c, i in zip(D["call"], D["tidx"])])
x, feet = D["x"], D["feet"]
for pit, lo, hi, key in ((1, 980, 1140, "p1"), (2, 1250, 1430, "p2")):
    p = D[key]
    mc = D["mcol"]
    m0 = (x >= lo) & (x <= hi) & (D["camsrc"] == 1)
    print(f"=== pit {pit}: median z37 by p bin (rows) and Mario col bin (cols 35-37,37-39,39-41,41-43,43-46); G=ground A=air")
    for b in range(32, 60, 2):
        line = f" p {b:2d}-{b + 2:2d}:"
        for c0, c1 in ((35, 37), (37, 39), (39, 41), (41, 43), (43, 46)):
            for ph, pm in (("G", (feet >= 71) & (feet <= 73)), ("A", feet <= 68)):
                m = m0 & (p >= b) & (p < b + 2) & (mc >= c0) & (mc < c1) & pm
                line += f" {ph}{np.median(z[m]):5.1f}({m.sum()})" if m.sum() else f" {ph}   . (0)"
        print(line)
