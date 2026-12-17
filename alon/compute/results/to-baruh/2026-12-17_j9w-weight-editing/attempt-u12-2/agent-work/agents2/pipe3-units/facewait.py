"""Hidden-unit time courses during face waits (x == 722 on the ground) in call 2 (current network).
For each face wait: per decision the activations of units that change by more than THR over the wait.
python facewait.py EP [EP...]"""
import sys

import numpy as np

from common import NETS, SHORT, load_call, load_net, pre

w = load_net(NETS[2])
d = load_call(2)
ep, st, x, a, rnd = d["episode"], d["step"], d["x_before"], d["action"], d["random"]
for e in [int(s) for s in sys.argv[1:]]:
    m = np.flatnonzero((ep == e) & (x == 722))
    if len(m) == 0:
        continue
    Z = pre(w, d["feat"][m])
    Hh = np.maximum(Z, 0)
    rng = Hh.max(0) - Hh.min(0)
    units = [u for u in np.argsort(-rng)[:14] if rng[u] > 2]
    print(f"== ep {e}: {len(m)} decisions at x 722 (steps {st[m[0]]}-{st[m[-1]]}); units with largest range: {units}")
    print("step act  | " + " ".join(f"{u:5d}" for u in units))
    for k, i in enumerate(m):
        print(f"{st[i]:4d} {SHORT[a[i]]:4s}{'*' if rnd[i] else ' '}| " + " ".join(f"{Hh[k, u]:5.1f}" for u in units))
