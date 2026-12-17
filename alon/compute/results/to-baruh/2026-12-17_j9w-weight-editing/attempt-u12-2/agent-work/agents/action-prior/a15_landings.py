"""Landing decisions with A held: how far is a no-A rightward action (R+B / R) from winning?
Also the same gap in ascent decisions (where releasing A would cut the jump)."""
import numpy as np
from common import *

t = load_trace()
q, x, ep, st, act, rnd = t["q"], t["x_before"], t["episode"], t["step"], t["action"], t["random"]
c = np.load(ROOT / "work" / "agents" / "action-prior" / "context.npz")
phase, reg = c["phase"], c["reg"]
tr = np.load(ROOT / "work" / "agents" / "action-prior" / "mario_track.npz")
bot = tr["bot"]
cat = category(q.max(1))
N = len(x)
g = ~rnd
A = HAS_A[act]
same_p = np.r_[False, ep[1:] == ep[:-1]]
prvA = np.r_[False, A[:-1]] & same_p
greedy = q.argmax(1)
gap_rb = q.max(1) - q[:, 3]                 # how much R+B must gain to become argmax
gap_noA_right = q.max(1) - q[:, [1, 3]].max(1)
SH = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]

print("=== goomba-1 deaths (ep 0,7,8,11,16,27,29): decisions from x>=240 until death ===")
for e in (0, 7, 8, 11, 16, 27, 29):
    m = np.flatnonzero((ep == e) & (x >= 236))
    s = []
    for i in m:
        s.append(f"{st[i]}:{x[i]}:{SH[act[i]]}{'*' if rnd[i] else ''}:{phase[i]}{bot[i]}:prevA{int(prvA[i])}:gapRB={gap_rb[i]:.2f}")
    print(f"ep {e:2d}: " + "  ".join(s))

print("\n=== pipe-3 arrivals: decisions with 690<=x<=723 before first stuck (maxQ<5) ===")
for e in (1, 3, 4, 13, 15, 19, 22, 23, 28, 18, 25, 14):
    m = np.flatnonzero((ep == e) & (x >= 640) & (x <= 724))
    if len(m) == 0:
        continue
    first_stuck = m[np.argmax(q[m].max(1) < 5)] if (q[m].max(1) < 5).any() else m[-1]
    m = m[(m <= first_stuck + 2)][-12:]
    s = []
    for i in m:
        s.append(f"{st[i]}:{x[i]}:{SH[act[i]]}{'*' if rnd[i] else ''}:{phase[i]}{bot[i]}:pA{int(prvA[i])}:gRB={gap_rb[i]:.2f}:mq{q[i].max():.0f}")
    print(f"ep {e:2d}: " + "  ".join(s))
