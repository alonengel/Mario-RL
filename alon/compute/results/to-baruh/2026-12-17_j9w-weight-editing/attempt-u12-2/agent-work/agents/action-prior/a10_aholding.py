"""A-button holding policy: when does the network hold A, release it, and do jumps start properly?"""
import numpy as np
from common import *

t = load_trace()
q, x, ep, st, act, rnd = t["q"], t["x_before"], t["episode"], t["step"], t["action"], t["random"]
c = np.load(ROOT / "work" / "agents" / "action-prior" / "context.npz")
phase, reg, onsurf, air, dv, reliable = c["phase"], c["reg"], c["onsurf"], c["air"], c["dv"], c["reliable"]
N = len(x)
mq = q.max(1)
cat = category(mq)
g = ~rnd
greedy = q.argmax(1)
A = HAS_A[act]           # A held during decision i (actual executed action, incl. random)
same_p = np.r_[False, ep[1:] == ep[:-1]]
same_n = np.r_[ep[1:] == ep[:-1], False]
prvA = np.r_[False, A[:-1]] & same_p
nxtI = np.minimum(np.arange(N) + 1, N - 1)
x_next = np.where(same_n, x[nxtI], x)

# 1) A held vs phase, in normal / intermediate states (network's greedy choice)
print("=== greedy choice contains A, by phase (normal / intermediate / stuck) ===")
for cc in (2, 1, 0):
    for p in "GUD?":
        mk = g & (cat == cc) & (phase == p)
        if mk.sum() < 5:
            continue
        hA = HAS_A[greedy[mk]].mean()
        hh = np.bincount(greedy[mk], minlength=12)
        top = np.argsort(-hh)[:5]
        print(f"  {CATN[cc]:13s} {p}: n={mk.sum():5d} fracA={hA:.2f}  top: " + ", ".join(f"{NAMES[a]}:{hh[a]}" for a in top if hh[a]))

# 2) Jump starts (on surface at i, clearly airborne & rising at i+1)
js = onsurf & same_n & air[nxtI] & (dv <= -3)
print(f"\n=== detected jump starts: {js.sum()} ===")
a_now = A[js]
a_prev = prvA[js]
print("  action at start has A:", a_now.mean().round(3), "  previous action had A:", a_prev.mean().round(3))
print("  combos (prevA, nowA):", {(int(p), int(n)): int(((a_prev == p) & (a_now == n)).sum()) for p in (0, 1) for n in (0, 1)})
h = np.bincount(act[js], minlength=12)
print("  executed action at jump start:", {NAMES[a]: int(h[a]) for a in range(12) if h[a]})
hp = np.bincount(act[np.maximum(np.flatnonzero(js) - 1, 0)], minlength=12)
print("  executed action BEFORE jump start:", {NAMES[a]: int(hp[a]) for a in range(12) if hp[a]})
print("  jump-start category:", {CATN[k]: int((cat[js] == k).sum()) for k in (2, 1, 0)}, " random at start:", int(rnd[js].sum()))

# 3) On-surface decisions: was a jump possible (A released before) and did the network press A?
print("\n=== on-surface decisions (phase G), executed-action view ===")
for cc in (2, 1, 0):
    mk = (phase == "G") & (cat == cc) & same_p
    n = mk.sum()
    held = mk & prvA & A          # A held from before: no jump possible
    press = mk & ~prvA & A        # rising edge: jump should start
    rel = mk & ~A                 # A released on the ground
    print(f"  {CATN[cc]:13s} n={n:5d}: A held over (no jump possible) {held.sum():5d} | rising edge (jump) {press.sum():5d} | no A {rel.sum():5d}")

# 4) Landings: phase D at i-1 (falling) and on surface at i
prv_phase = np.concatenate([np.array(["?"]), phase[:-1]])
land = (phase == "G") & (prv_phase == "D") & same_p
print(f"\n=== landings detected: {land.sum()} ===")
idx = np.flatnonzero(land)
heldland = prvA[idx]
print("  A held in the decision before landing (executed):", heldland.mean().round(3))
# how long is A held continuously on the ground after landing, and does a jump follow?
lens, outcome = [], []
for i in idx:
    if not prvA[i]:
        lens.append(0)
        continue
    k = i
    L = 0
    while k < N and ep[k] == ep[i] and A[k]:
        L += 1
        k += 1
    lens.append(L)
lens = np.array(lens)
print("  after landing with A held: number of further decisions A stays held:",
      {"0(released before)": int((lens == 0).sum()), "1": int((lens == 1).sum()), "2-3": int(((lens >= 2) & (lens <= 3)).sum()),
       "4-10": int(((lens >= 4) & (lens <= 10)).sum()), ">10": int((lens > 10).sum())})
for cc in (2, 1, 0):
    mm = cat[idx] == cc
    if mm.sum():
        print(f"   {CATN[cc]}: landings {mm.sum()}, A held before landing {heldland[mm].mean():.2f}, mean hold after {lens[mm].mean():.2f}, held>3: {(lens[mm] > 3).sum()}")

# 5) by region: A-runs crossing landings in front of pipes
print("\n=== landings by region: (n, frac A held at landing, n held>3 after) ===")
for r in sorted(set(reg[idx])):
    mm = reg[idx] == r
    print(f"  {r:24s} n={mm.sum():3d} heldA={heldland[mm].mean():.2f} held>3={int((lens[mm] > 3).sum())}")

# 6) R+A+B vs R+B and R+A vs R+A+B choice on the surface vs in air (greedy, normal+intermediate)
print("\n=== Q difference R+A+B - R+B by phase (normal+interm, greedy) ===")
for p in "GUD?":
    mk = g & (cat >= 1) & (phase == p)
    d = q[mk, 4] - q[mk, 3]
    d2 = q[mk, 4] - q[mk, 2]
    print(f"  {p}: n={mk.sum():4d}  Q[RAB]-Q[RB]: mean {d.mean():6.2f} p10 {np.percentile(d,10):6.2f} p50 {np.median(d):6.2f} p90 {np.percentile(d,90):6.2f} | Q[RAB]-Q[RA]: p50 {np.median(d2):6.2f}")
for p in "G":
    for pa in (0, 1):
        mk = g & (cat >= 1) & (phase == p) & (prvA == pa)
        d = q[mk, 4] - q[mk, 3]
        print(f"  G with prev A={pa}: n={mk.sum():4d} Q[RAB]-Q[RB] p50 {np.median(d):6.2f}; greedy has A: {HAS_A[greedy[mk]].mean():.2f}")
