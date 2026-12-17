"""Margin M = max Q(non-rightward) - max Q(rightward) per recorded decision, by category and x range."""
import numpy as np
from common import *

t = load_trace()
q, x, ep, st, act, rnd = t["q"], t["x_before"], t["episode"], t["step"], t["action"], t["random"]
feat, exact, idx = load_feat()
w = load_w()
Q, Hs = q_from_feat(feat, w)
print("recompute vs trace: max|dQ| exact rows %.2e, all rows %.2e; argmax agree %.4f" % (
    np.abs(Q - q)[exact].max(), np.abs(Q - q).max(), (Q.argmax(1) == q.argmax(1)).mean()))
g = ~rnd
greedy = q.argmax(1)
print("greedy rows: argmax(q) == action:", (greedy[g] == act[g]).mean())
mq = q.max(1)
cat = category(mq)
M = margin(q)
pct = [5, 10, 25, 50, 75, 90, 95]

def describe(mask, label):
    m = M[mask]
    if len(m) == 0:
        return
    pos = m[m > 0]
    s = f"{label:28s} n={mask.sum():5d} frac M>0 (non-right chosen)={np.mean(m > 0):.3f}"
    if len(pos):
        s += "  | M>0: " + " ".join(f"p{p}={np.percentile(pos, p):.3f}" for p in (10, 25, 50, 75, 90)) + f" max={pos.max():.2f}"
    neg = -m[m <= 0]
    if len(neg):
        s += "  | M<=0 (right chosen, lead): p50=%.2f p10=%.2f" % (np.percentile(neg, 50), np.percentile(neg, 10))
    print(s)

print("\n=== M distribution by category (greedy decisions only, i.e. random==False) ===")
for c in (2, 1, 0):
    describe(g & (cat == c), CATN[c])
print("\n(all rows incl. random-forced rows; network preference)")
for c in (2, 1, 0):
    describe(cat == c, CATN[c] + " all")

print("\n=== quantiles of M per category (greedy) ===")
for c in (2, 1, 0):
    m = M[g & (cat == c)]
    print(f"{CATN[c]:14s} " + " ".join(f"p{p}={np.percentile(m, p):7.3f}" for p in pct))

print("\n=== by x range and category (greedy) ===")
edges = [0, 200, 240, 320, 440, 600, 700, 730, 800, 900, 1000, 1200, 1400, 1800]
for lo, hi in zip(edges[:-1], edges[1:]):
    for c in (2, 1, 0):
        mk = g & (cat == c) & (x >= lo) & (x < hi)
        if mk.sum():
            describe(mk, f"x {lo:4d}-{hi:4d} {CATN[c]}")

print("\n=== chosen non-rightward actions by category (greedy) ===")
for c in (2, 1, 0):
    mk = g & (cat == c)
    h = np.bincount(greedy[mk], minlength=12)
    print(CATN[c], {NAMES[a]: int(h[a]) for a in range(12) if h[a]})

print("\n=== stuck states: which rightward action is best (argmax over R set), and its gap to the overall max ===")
mk = g & (cat == 0)
br = RIGHT[q[mk][:, RIGHT].argmax(1)]
h = np.bincount(br, minlength=12)
print({NAMES[a]: int(h[a]) for a in RIGHT})
for c in (2, 1):
    mk = g & (cat == c) & (M > 0)
    br = RIGHT[q[mk][:, RIGHT].argmax(1)]
    h = np.bincount(br, minlength=12)
    print(CATN[c], "M>0 rows, best rightward:", {NAMES[a]: int(h[a]) for a in RIGHT})

print("\n=== stuck rows by episode and x ===")
mk = (cat == 0)
for e in np.unique(ep[mk]):
    m2 = mk & (ep == e)
    xs = x[m2]
    print(f"ep {e:2d}: n={m2.sum():4d} x range {xs.min()}-{xs.max()}  x mode {np.bincount(xs).argmax()}  frac M>0 {np.mean(M[m2 & g] > 0):.3f}  median M {np.median(M[m2 & g]):.3f} p90 M {np.percentile(M[m2 & g], 90):.3f} max {M[m2 & g].max():.3f}")
np.savez(ROOT / "work" / "agents" / "action-prior" / "margins.npz", M=M, cat=cat, Q=Q)
