"""List E2 flips in normal states and in regions f-h (pre-pipe2 .. pre-pipe3) for normal+interm."""
import numpy as np
from common import *

t = load_trace()
q, x, ep, st, act, rnd = t["q"], t["x_before"], t["episode"], t["step"], t["action"], t["random"]
c = np.load(ROOT / "work" / "agents" / "action-prior" / "context.npz")
phase, reg = c["phase"], c["reg"]
H = t["hidden"].astype(np.float32)
cat = category(q.max(1))
g = ~rnd
old = q.argmax(1)
A = HAS_A[act]
same_p = np.r_[False, ep[1:] == ep[:-1]]
prvA = np.r_[False, A[:-1]] & same_p
dQ = np.zeros_like(q)
dQ[:, RIGHT] += 0.04 * (H[:, 349] + H[:, 322])[:, None]
new = (q + dQ).argmax(1)
ch = (new != old) & g
for label, mk in (("normal", ch & (cat == 2)), ("interm f-h", ch & (cat == 1) & np.isin(reg, ["f:560-608 pre-pipe2", "g:608-700 pipe2/after", "h:700-736 pre-pipe3"]))):
    print(f"--- {label}: {mk.sum()}")
    for i in np.flatnonzero(mk):
        print(f"  ep {ep[i]:2d} step {st[i]:4d} x {x[i]:4d} maxQ {q[i].max():6.1f} phase {phase[i]} prevA {int(prvA[i])}  {NAMES[old[i]]} -> {NAMES[new[i]]}"
              f"  (gate {H[i,349]+H[i,322]:.1f}, margin {q[i].max()-q[i,RIGHT].max():.2f})")
