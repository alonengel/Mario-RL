"""At the static pipe-3 face in trace 002 death episodes, which hidden units change as the goomba comes?
Prints per decision the activations (current net) of units that vary most over the static stretch."""
import numpy as np

from common import ME, SHORT, load_call

d = load_call(2, feat=False)
T = np.load(ME / "table_002.npz")
hc = T["hc"]
ep, st, x, act = d["episode"], d["step"], d["x_before"], d["action"]
cases = {0: (89, 93), 1: (83, 87), 13: (80, 84), 19: (79, 83), 12: (153, 163), 21: (160, 181)}
for e, (s0, s1) in cases.items():
    m = np.flatnonzero((ep == e) & (st >= s0) & (st <= s1))
    H = hc[m]
    var = H.max(0) - H.min(0)
    top = np.argsort(-var)[:8]
    print(f"ep {e} steps {s0}-{s1}: units varying most: {list(top)}")
    print("   step  x   act  | " + " ".join(f"{u:5d}" for u in top) + " |  122")
    for j, i in enumerate(m):
        print(f"   {st[i]:4d} {x[i]:4d} {SHORT[act[i]]:4s} | " + " ".join(f"{H[j, u]:5.1f}" for u in top)
              + f" | {hc[i, 122]:5.1f}")
