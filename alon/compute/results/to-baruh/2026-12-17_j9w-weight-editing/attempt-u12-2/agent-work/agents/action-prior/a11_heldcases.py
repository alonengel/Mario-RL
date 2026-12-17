"""List normal/intermediate on-surface decisions where A was held over from the previous decision."""
import numpy as np
from common import *

t = load_trace()
q, x, ep, st, act, rnd = t["q"], t["x_before"], t["episode"], t["step"], t["action"], t["random"]
c = np.load(ROOT / "work" / "agents" / "action-prior" / "context.npz")
phase, reg = c["phase"], c["reg"]
tr = np.load(ROOT / "work" / "agents" / "action-prior" / "mario_track.npz")
top, bot, sup = tr["top"], tr["bot"], tr["support"]
N = len(x)
cat = category(q.max(1))
A = HAS_A[act]
same_p = np.r_[False, ep[1:] == ep[:-1]]
prvA = np.r_[False, A[:-1]] & same_p
mk = (phase == "G") & (cat >= 1) & prvA & A & ~rnd
idx = np.flatnonzero(mk)
print("n =", len(idx))
print("by region:", {r: int((reg[idx] == r).sum()) for r in sorted(set(reg[idx]))})
SH = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
shown = 0
last = -10
for i in idx:
    if i - last < 4:
        last = i
        continue
    last = i
    lo, hi = max(i - 5, 0), min(i + 5, N)
    seq = []
    for k in range(lo, hi):
        if ep[k] != ep[i]:
            continue
        mark = ">" if k == i else " "
        seq.append(f"{mark}{st[k]}:{x[k]}:{SH[act[k]]}{'*' if rnd[k] else ''}:{phase[k]}{bot[k]}:{q[k].max():.0f}")
    print(f"ep {ep[i]:2d} " + " ".join(seq))
    shown += 1
    if shown >= 40:
        break
