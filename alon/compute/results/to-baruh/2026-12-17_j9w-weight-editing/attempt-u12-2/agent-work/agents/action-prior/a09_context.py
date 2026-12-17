"""Context of non-rightward greedy choices in normal (maxQ>40) and intermediate states.
Phase from the Mario tracker: G = on surface, U = rising, D = falling, ? = unknown/unreliable."""
import numpy as np
from common import *

t = load_trace()
q, x, ep, st, act, rnd = t["q"], t["x_before"], t["episode"], t["step"], t["action"], t["random"]
tr = np.load(ROOT / "work" / "agents" / "action-prior" / "mario_track.npz")
top, bot, sup = tr["top"], tr["bot"], tr["support"]
N = len(x)
mq = q.max(1)
cat = category(mq)
M = margin(q)
greedy = q.argmax(1)
g = ~rnd
height = bot - top + 1
reliable = (top >= 0) & (height >= 3) & (height <= 7)
# next/prev index in same episode
nxt = np.arange(N) + 1
nxt[-1] = N - 1
same_n = np.r_[ep[1:] == ep[:-1], False]
prv = np.arange(N) - 1
prv[0] = 0
same_p = np.r_[False, ep[1:] == ep[:-1]]
onsurf = reliable & (bot >= sup - 2)
air = reliable & (bot <= sup - 4)
dv = np.where(same_n & reliable & reliable[nxt], bot[nxt] - bot, 0)   # >0 = moving down
phase = np.full(N, "?", dtype="<U1")
phase[onsurf] = "G"
phase[air & (dv < 0)] = "U"
phase[air & (dv >= 0)] = "D"
# Ground but leaving next frame -> jump start
jumpstart = onsurf & same_n & air[nxt] & (dv <= -3)
np.save(ROOT / "work" / "agents" / "action-prior" / "phase.npy", phase)

print("phase counts (all rows):", {p: int((phase == p).sum()) for p in "GUD?"})
dx_next = np.where(same_n, x[nxt] - x, 0)
dx_prev = np.where(same_p, x - x[prv], 0)


def region(xx):
    if xx < 230: return "a:<230 open"
    if xx < 320: return "b:230-320 ?blk/goomba1"
    if xx < 410: return "c:320-410 bricks"
    if xx < 448: return "d:410-448 pre-pipe1"
    if xx < 560: return "e:448-560 pipe1"
    if xx < 608: return "f:560-608 pre-pipe2"
    if xx < 700: return "g:608-700 pipe2/after"
    if xx < 736: return "h:700-736 pre-pipe3"
    if xx < 800: return "i:736-800 pipe3/after"
    if xx < 912: return "j:800-912 pre-pipe4"
    if xx < 1000: return "k:912-1000 pipe4"
    return "l:>=1000"


reg = np.array([region(v) for v in x])
for c in (2, 1):
    mk = g & (cat == c) & (M > 0)
    print(f"\n=== {CATN[c]}: non-rightward greedy choices n={mk.sum()} (of {(g & (cat == c)).sum()}) ===")
    acts = greedy[mk]
    h = np.bincount(acts, minlength=12)
    print("by action:", {NAMES[a]: int(h[a]) for a in NONRIGHT if h[a]})
    print("by phase x action:")
    for p in "GUD?":
        mm = mk & (phase == p)
        hh = np.bincount(greedy[mm], minlength=12)
        print(f"  {p}: n={mm.sum():4d} ", {NAMES[a]: int(hh[a]) for a in NONRIGHT if hh[a]})
    print("phase distribution of ALL greedy decisions in this category:", {p: int(((phase == p) & g & (cat == c)).sum()) for p in "GUD?"})
    print("frac non-right by phase:", {p: round(float(np.mean(M[g & (cat == c) & (phase == p)] > 0)), 3) for p in "GUD?" if (g & (cat == c) & (phase == p)).sum()})
    print("by region (n non-right / n all, top actions, median M):")
    for r in sorted(set(reg)):
        mm = mk & (reg == r)
        al = g & (cat == c) & (reg == r)
        if al.sum() == 0:
            continue
        hh = np.bincount(greedy[mm], minlength=12)
        top3 = np.argsort(-hh)[:4]
        ph = {p: int(((phase == p) & mm).sum()) for p in "GUD?"}
        print(f"  {r:24s} {mm.sum():4d}/{al.sum():4d}  " + ", ".join(f"{NAMES[a]}:{hh[a]}" for a in top3 if hh[a]) +
              (f"  medM={np.median(M[mm]):.2f}" if mm.sum() else "") + f"  phase {ph}")
    # velocity effect: non-right on ground -> deceleration?
    for a in (0, 6, 7, 8, 11, 5):
        mm = mk & (greedy == a)
        if mm.sum() == 0:
            continue
        print(f"  {NAMES[a]:5s}: n={mm.sum():3d} mean dx_prev={dx_prev[mm].mean():5.2f} dx_next={dx_next[mm].mean():5.2f}  "
              f"(G: n={(mm & (phase == 'G')).sum()} dprev={dx_prev[mm & (phase == 'G')].mean() if (mm & (phase == 'G')).sum() else 0:5.2f} dnext={dx_next[mm & (phase == 'G')].mean() if (mm & (phase == 'G')).sum() else 0:5.2f})")
np.savez(ROOT / "work" / "agents" / "action-prior" / "context.npz", phase=phase, reg=reg, jumpstart=jumpstart,
         reliable=reliable, onsurf=onsurf, air=air, dv=dv)
