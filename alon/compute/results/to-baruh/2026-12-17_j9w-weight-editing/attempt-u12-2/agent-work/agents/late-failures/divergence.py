"""For each episode: decisions (x in [XMIN, XMAX)) where the edited network's greedy action differs from the
recomputed base greedy action (non-random rows). python divergence.py EDIT [XMIN] [XMAX] [EPS]
EDIT = path prefix of offline.py outputs (EDIT_ae.npy, EDIT_ab.npy)."""
import sys

import numpy as np

from common import load, SHORT

d = load()
ep, step, x, q, act, rnd = d["ep"], d["step"], d["x"], d["q"], d["act"], d["rnd"]
pre = sys.argv[1].replace(".npz", "")
ae = np.load(pre + "_ae.npy")
ab = np.load(pre + "_ab.npy")
xmin = int(sys.argv[2]) if len(sys.argv) > 2 else 0
xmax = int(sys.argv[3]) if len(sys.argv) > 3 else 99999
eps = [int(e) for e in sys.argv[4].split(",")] if len(sys.argv) > 4 else list(np.unique(ep))
for e in eps:
    m = np.flatnonzero((ep == e) & ~rnd & (x >= xmin) & (x < xmax) & (ab != ae))
    if len(m) == 0:
        print(f"ep {e:2d}: no change in x [{xmin},{xmax})")
        continue
    i = m[0]
    print(f"ep {e:2d}: first change step {step[i]} x {x[i]} (Q {q[i].max():.0f}): {SHORT[ab[i]]} -> {SHORT[ae[i]]}; "
          f"n changes {len(m)}; first 10: " + " ".join(f"{step[j]}:{x[j]}:{SHORT[ab[j]]}>{SHORT[ae[j]]}" for j in m[:10]))
