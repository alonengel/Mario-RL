"""Decompose Q[a]-Q[b] (try1, exact hidden) into unit contributions at chosen decisions; prints the units with the
largest mean |contribution| and per-decision values. Usage:
python work/analysis/late/l17_decomp.py A B CALL EP STEP [STEP ...] [-- CALL EP STEP ...]"""
import sys
import numpy as np
from latelib import load, load_weights, short, HERE, ROOT

w1 = load_weights(ROOT / "work" / "try1.npz")
W9 = w1["9.weight"].astype(np.float64)
b9 = w1["9.bias"].astype(np.float64)
a, b = int(sys.argv[1]), int(sys.argv[2])
groups, cur = [], []
for t in sys.argv[3:]:
    if t == "--":
        groups.append(cur)
        cur = []
    else:
        cur.append(int(t))
groups.append(cur)
H, lab = [], []
for g in groups:
    call, e, steps = g[0], g[1], g[2:]
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    pos = {r: j for j, r in enumerate(c["rows"])}
    for s in steps:
        i = int(np.flatnonzero((tr["episode"] == e) & (tr["step"] == s))[0])
        H.append(c["h"][pos[i]])
        lab.append(f"c{call}e{e}s{s}")
H = np.array(H, dtype=np.float64)
contrib = H * (W9[a] - W9[b])[None, :]
tot = contrib.sum(1) + b9[a] - b9[b]
print(f"Q[{short(a)}]-Q[{short(b)}]: " + " ".join(f"{l}:{t:+.2f}" for l, t in zip(lab, tot)))
order = np.argsort(-np.abs(contrib).mean(0))[:16]
for u in order:
    print(f" u{u:3d} w {W9[a,u]-W9[b,u]:+.3f} | " + " ".join(f"{v:+6.2f}" for v in contrib[:, u]) +
          " | h " + " ".join(f"{v:5.1f}" for v in H[:, u]))
