"""Hidden units during the early ascent of jumps (esp. towards tall pipes) vs other states.
Usage: python units_ascent.py CALL
Sets (greedy rows only unless noted):
  E    early ascent: k = 1..3 decisions after a ground take-off (jump_start), Mario still rising
       (A held continuously since take-off up to k-1), any x
  EP   E with take-off x in the pipe-3/4 run-up zones [640,722) or [820,898)
  EO   E elsewhere
  D    descending airborne rows
  G    on ground, not stuck (qmax >= 5), dx >= 4 (running)
  B    on ground at a pipe base (x 715..723 or 890..899)
  S    stuck states (qmax < 5)
For each unit: mean activation per set, and its push on A-vs-nonA at the pivotal choice R+A+B vs noop
(W9[4,u] - W9[0,u]) and R+A+B vs up (W9[4,u]-W9[11,u]).
Also decomposes Q[RAB]-Q[noop] at the take-off+1 decisions of the pipe-3 approaches."""
import sys
import numpy as np
from common import load, base, SHORT, HOLDS_A, HERE

np.set_printoptions(precision=2, suppress=True, linewidth=200)
call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
res, tr, z = load(call)
w = base()
W9, b9 = w["9.weight"].astype(np.float64), w["9.bias"].astype(np.float64)
H = tr["hidden"].astype(np.float64)
ep, st, act, rnd, xb = tr["episode"], tr["step"], tr["action"], tr["random"], tr["x_before"]
n = len(ep)
holdsA = HOLDS_A[act]

# k since take-off with continuous A hold
ksince = np.full(n, -1)
for i in np.flatnonzero(z["jump_start"]):
    k = 1
    while i + k < n and ep[i + k] == ep[i] and st[i + k] == st[i] + k and not z["on_ground"][i + k] and k <= 6:
        if not holdsA[i + k - 1]:
            break
        ksince[i + k] = k
        k += 1
row0 = np.full(n, -1)
x0 = np.full(n, -1)
for i in np.flatnonzero(z["jump_start"]):
    for k in range(1, 7):
        if i + k < n and ksince[i + k] == k:
            row0[i + k] = z["mario_row_bottom"][i]
            x0[i + k] = xb[i]
np.savez(HERE / f"ksince_{call:03d}.npz", ksince=ksince, row0=row0, x0=x0)

greedy = ~rnd
pz = ((x0 >= 640) & (x0 < 722)) | ((x0 >= 820) & (x0 < 898))
E = greedy & (ksince >= 1) & (ksince <= 3) & (row0 >= 66)
EP = E & pz
EO = E & ~pz
D = greedy & z["descending"].astype(bool)
G = greedy & z["on_ground"].astype(bool) & (z["qmax"] >= 5) & (z["dx"] >= 4)
B = greedy & z["on_ground"].astype(bool) & (((xb >= 715) & (xb <= 723)) | ((xb >= 890) & (xb <= 899)))
S = greedy & (z["qmax"] < 5)
sets = {"E": E, "EP": EP, "EO": EO, "D": D, "G": G, "B": B, "S": S}
for k, m in sets.items():
    print(f"{k}: {m.sum()} rows")
means = {k: H[m].mean(0) for k, m in sets.items()}

d_noop = W9[4] - W9[0]
d_up = W9[4] - W9[11]
d_rb = W9[4] - W9[3]
# A-pref push: RAB minus mean of the non-A actions
nonA = [0, 1, 3, 6, 8, 10, 11]
d_nonA = W9[4] - W9[nonA].mean(0)

print("\nUnits ranked by mean activation in EP minus max(G, D):")
score = means["EP"] - np.maximum(means["G"], means["D"])
order = np.argsort(-score)
print(" unit   EP     EO     E      D      G      B      S   | RAB-0  RAB-U  RAB-RB RAB-nonA | w7 rowL2")
rowl2 = np.sqrt((w["7.weight"].astype(np.float64) ** 2).sum(1))
for u in order[:25]:
    print(f" {u:4d} " + " ".join(f"{means[k][u]:6.2f}" for k in ["EP", "EO", "E", "D", "G", "B", "S"])
          + f" | {d_noop[u]:+.3f} {d_up[u]:+.3f} {d_rb[u]:+.3f} {d_nonA[u]:+.3f} | {rowl2[u]:.2f}")

print("\nUnits ranked by mean activation in E minus max(G, D, B):")
score2 = means["E"] - np.maximum(np.maximum(means["G"], means["D"]), means["B"])
order2 = np.argsort(-score2)
for u in order2[:25]:
    print(f" {u:4d} " + " ".join(f"{means[k][u]:6.2f}" for k in ["EP", "EO", "E", "D", "G", "B", "S"])
          + f" | {d_noop[u]:+.3f} {d_up[u]:+.3f} {d_rb[u]:+.3f} {d_nonA[u]:+.3f} | {rowl2[u]:.2f}")

# contribution decomposition of Q[RAB]-Q[noop] in EP vs EO
print("\nMean Q[RAB]-Q[noop] in EP:", (H[EP] @ d_noop + b9[4] - b9[0]).mean(), " in EO:", (H[EO] @ d_noop + b9[4] - b9[0]).mean())
cEP = means["EP"] * d_noop
cEO = means["EO"] * d_noop
diff = cEP - cEO
o = np.argsort(diff)
print("Units that most lower RAB-vs-noop in EP relative to EO (contribution EP, EO, diff, actEP, actEO, w):")
for u in o[:15]:
    print(f"  {u:4d} {cEP[u]:+7.3f} {cEO[u]:+7.3f} {diff[u]:+7.3f}  act {means['EP'][u]:6.2f} {means['EO'][u]:6.2f}  w {d_noop[u]:+.3f}")
print("Units that most raise RAB-vs-noop in EP relative to EO:")
for u in o[::-1][:10]:
    print(f"  {u:4d} {cEP[u]:+7.3f} {cEO[u]:+7.3f} {diff[u]:+7.3f}  act {means['EP'][u]:6.2f} {means['EO'][u]:6.2f}  w {d_noop[u]:+.3f}")

# per-decision decomposition at the pipe-3 take-off+1 decisions
print("\nTake-off+1 decisions of pipe-3 run-up jumps: Q[RAB]-Q[noop] and top contributions")
for e, s in [(1, 78), (13, 75), (23, 81), (9, 80), (15, 72), (17, 87), (22, 137), (24, 78), (21, 106)]:
    i = np.flatnonzero((ep == e) & (st == s))[0]
    c = H[i] * d_noop
    tot = c.sum() + b9[4] - b9[0]
    oo = np.argsort(c)
    neg = " ".join(f"{u}:{c[u]:+.2f}" for u in oo[:6])
    pos = " ".join(f"{u}:{c[u]:+.2f}" for u in oo[::-1][:6])
    print(f"  ep {e:2d} s {s:3d} act {SHORT[act[i]]:3s} RAB-noop {tot:+.2f} | most negative {neg} | most positive {pos}")
