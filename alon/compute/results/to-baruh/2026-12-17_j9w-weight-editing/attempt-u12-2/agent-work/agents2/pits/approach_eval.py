"""For an edited network: along every unique pit approach (ahead -48..+60), show the new unit's activation and
every greedy decision change vs the current network s2.  python approach_eval.py EDIT.npz UNIT"""
import sys
from pathlib import Path

import numpy as np

from common import SHORT, feats, net, qh, trace

HERE = Path(__file__).resolve().parent
new = net(sys.argv[1])
U = int(sys.argv[2])
ref = net("s2")
APP = {1: [(0, 2), (0, 9), (0, 12), (0, 17), (0, 26), (1, 2), (1, 3), (1, 10), (1, 18), (1, 20), (1, 22), (1, 26), (1, 28),
           (2, 2), (2, 7), (2, 8), (2, 11), (2, 20), (2, 26)],
       2: [(0, 2), (0, 17), (1, 2), (1, 10), (1, 20), (1, 22), (1, 26), (1, 28), (2, 2), (2, 7), (2, 11), (2, 20), (2, 26)]}
R = {}
for c in (0, 1, 2):
    f, ex, _ = feats(c)
    q0, h0, z0 = qh(ref, f)
    q1, h1, z1 = qh(new, f)
    R[c] = (q0, q1, h1[:, U], trace(c), np.load(HERE / f"track_{c}.npz")["bottom"])
for pit, edge in ((1, 1104), (2, 1376)):
    print(f"######## pit {pit}  (entries: ahead phase old->new [unit activation])")
    for c, e in APP[pit]:
        q0, q1, hu, t, bot = R[c]
        m = np.flatnonzero(t["episode"] == e)
        s = []
        for i in m:
            a = edge - t["x_before"][i]
            if not (-48 <= a <= 60):
                continue
            b = bot[i]
            ph = "G" if 71 <= b <= 73 else ("P" if b >= 74 else ("u" if b < bot[i - 1] else ("d" if b > bot[i - 1] else "^")) if np.isfinite(b) else "?")
            g0, g1 = int(q0[i].argmax()), int(q1[i].argmax())
            if hu[i] > 0 or g0 != g1:
                mark = f"{SHORT[g0]}->{SHORT[g1]}" if g0 != g1 else SHORT[g0]
                s.append(f"{a:+d}{ph} {mark}[{hu[i]:.1f}]{'*' if t['random'][i] else ''}")
        if s:
            print(f"  c{c}e{e:02d}: " + " | ".join(s))
