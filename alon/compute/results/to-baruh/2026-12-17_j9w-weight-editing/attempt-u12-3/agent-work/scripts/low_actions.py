"""Policy actions in the LOW / near-pipe regime of a call, and which games chose L-family actions there.
python low_actions.py CALL"""
import sys

import numpy as np

from common import NAMES, load_trace

call = int(sys.argv[1])
t, res = load_trace(call)
q, act, rnd, ep, x = t["q"], t["action"], t["random"], t["episode"], t["x_before"]
qmax = q.max(1)
pol = ~rnd
for name, m in (("Qmax<=5", qmax <= 5), ("5<Qmax<=30", (qmax > 5) & (qmax <= 30))):
    s = pol & m
    hist = np.bincount(act[s], minlength=12)
    print(f"{name}: {s.sum()} policy decisions:", {NAMES[a]: int(hist[a]) for a in np.argsort(-hist) if hist[a]})
L = np.isin(act, [6, 7, 8, 9])
s = pol & L & (qmax <= 30)
print("\nL-family policy decisions with Qmax<=30, by game (x list):")
for e in np.unique(ep[s]):
    xs = x[s & (ep == e)]
    end = res["episodes"][e]
    print(f"  ep {e:2d} ({end['end']} at {end['max_x']}): {len(xs)} decisions at x {sorted(set(xs.tolist()))[:12]}")
