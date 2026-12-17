"""Pairwise attribution: difference of the gap Q[A-action]-Q[twin] between a death row and its survivor twin,
split into per-unit terms (h_death - h_surv) * (W9[A]-W9[twin]). Plus gap vs twin at the critical rows."""
from fg import *  # noqa

t, res, w = load_all()
H = t["hidden"].astype(np.float64)
W9, b9 = w["9.weight"].astype(np.float64), w["9.bias"].astype(np.float64)
q = t["q"]
R = lambda e, p: ep_rows(t, e)[p]  # noqa


def gap_terms(i, A, B):
    return H[i] * (W9[A] - W9[B]), b9[A] - b9[B]


def pair(di, si, A, B, title, k=10):
    dd, bd = gap_terms(di, A, B)
    ds, _ = gap_terms(si, A, B)
    diff = dd - ds
    o = np.argsort(-np.abs(diff))[:k]
    print(f"\n{title}: gap Q[{SHORT[A]}]-Q[{SHORT[B]}] death {dd.sum() + bd:+.2f} vs survivor {ds.sum() + bd:+.2f} "
          f"(difference {diff.sum():+.2f}); top unit terms (h_death, h_surv, W9 diff, term):")
    print("   " + "  ".join(f"{u}:({H[di, u]:.1f},{H[si, u]:.1f},{W9[A, u] - W9[B, u]:+.2f})={diff[u]:+.2f}" for u in o))


# Type I: identical Mario sprite (feet ~66), death presses RAB at x246/247, survivor picks RB at x238
pair(R(11, 24), R(2, 43), 4, 3, "ep11 p24 (x246, RAB) vs ep2 p43 (x238, RB)")
pair(R(16, 23), R(2, 43), 4, 3, "ep16 p23 (x247, RAB) vs ep2 p43 (x238, RB)")
# Type II: touchdown (descending, feet ~69) vs survivor rising frame right after take-off (T+1), RA vs R
for si, nm in [(R(2, 45), "ep2 p45 T+1"), (R(10, 27), "ep10 p27 T+1"), (R(22, 30), "ep22 p30 T+1")]:
    pair(R(8, 20), si, 2, 1, f"ep8 p20 (x266 touchdown, RA) vs {nm} (RA)")
# first ground row c (A held) vs survivor take-off T (A released): same choice RAB, different hidden button state
pair(R(8, 21), R(10, 26), 4, 3, "ep8 p21 (x275 first ground, RAB) vs ep10 p26 (x254 take-off, RAB)")
pair(R(11, 25), R(10, 26), 4, 3, "ep11 p25 (x258 first ground, RAB) vs ep10 p26 (x254 take-off, RAB)")
# cosine similarity of hidden vectors
def cos(i, j):
    return float(H[i] @ H[j] / np.linalg.norm(H[i]) / np.linalg.norm(H[j]))
print("\ncosine(hidden): ep8p20 vs ep2p45 %.3f | ep8p20 vs ep2p44 %.3f | ep11p24 vs ep2p43 %.3f | ep11p24 vs ep2p44 %.3f"
      % (cos(R(8, 20), R(2, 45)), cos(R(8, 20), R(2, 44)), cos(R(11, 24), R(2, 43)), cos(R(11, 24), R(2, 44))))
print("cosine(hidden): ep8p21 vs ep10p26 %.3f | ep11p25 vs ep10p26 %.3f | ep16p24 vs ep10p26 %.3f"
      % (cos(R(8, 21), R(10, 26)), cos(R(11, 25), R(10, 26)), cos(R(16, 24), R(10, 26))))
