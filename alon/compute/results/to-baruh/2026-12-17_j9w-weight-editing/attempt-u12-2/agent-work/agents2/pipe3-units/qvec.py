"""Full Q vectors (current network) at selected decisions, relative to the best action.
python qvec.py CALL:EP:STEP [CALL:EP:STEP ...]"""
import sys

import numpy as np

from common import ME, NETS, SHORT, load_call, load_net, pre, qfrom

w = load_net(NETS[2])
cache = {}
for key in sys.argv[1:]:
    c, e, s = map(int, key.split(":"))
    if c not in cache:
        cache[c] = (load_call(c), np.load(ME / f"track{c:03d}.npz"))
    d, tr = cache[c]
    i = np.flatnonzero((d["episode"] == e) & (d["step"] == s))[0]
    q = qfrom(w, pre(w, d["feat"][i:i + 1]))[0]
    b = q.max()
    print(f"c{c} ep{e:2d} s{s:3d} x{d['x_before'][i]} h{tr['height'][i]:5.1f} act {SHORT[d['action'][i]]:4s} | "
          + " ".join(f"{SHORT[k]}:{q[k] - b:+.2f}" for k in range(12)))
