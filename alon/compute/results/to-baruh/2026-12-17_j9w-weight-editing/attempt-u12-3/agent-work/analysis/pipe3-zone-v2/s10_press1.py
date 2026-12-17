"""Decisions right after a fresh ground press (press+1) in the running regime, calls 000+001: which units separate the
CUT rows (argmax without A) from the HELD rows (argmax with A)? Also prints the unit values at the four pipe-zone cuts
(eps 1, 13, 23 before pipe 3; ep 17 on the pipe-2 top) and the Q gap noop/RB vs RAB."""
import numpy as np

from p3c import HAS_A, HERE, SHORT, auc, load_trace, exact_hidden, weights

recs = []
for call in (0, 1):
    t, _ = load_trace(call)
    rows, h, q = exact_hidden(call)
    P = np.load(HERE / f"lab_{call:03d}.npz")
    j_of = np.full(len(t["episode"]), -1)
    j_of[rows] = np.arange(len(rows))
    ep, act, x, rnd = t["episode"], t["action"], t["x_before"], t["random"]
    for i in range(1, len(ep) - 1):
        if ep[i + 1] != ep[i] or ep[i - 1] != ep[i]:
            continue
        if not HAS_A[act[i]] or HAS_A[act[i - 1]] or P["phase"][i] != 0 or rnd[i]:
            continue
        k = i + 1
        if j_of[k] < 0 or q[j_of[k]].max() <= 20 or rnd[k]:
            continue
        a1 = int(np.argmax(q[j_of[k]]))
        recs.append((call, int(ep[i]), int(x[k]), HAS_A[a1], h[j_of[k]].astype(np.float64), q[j_of[k]].astype(np.float64), a1))
cut = np.array([not r[3] for r in recs])
Hh = np.array([r[4] for r in recs])
print(f"press+1 rows (fresh ground press at k, Qmax(k+1) > 20, both non-random): {len(recs)}; cut {cut.sum()} held {(~cut).sum()}")
res = []
for u in np.flatnonzero(Hh.mean(0) > 0.5):
    res.append((auc(Hh[cut, u], Hh[~cut, u]), u))
res.sort(reverse=True)
for a, u in res[:8] + res[-5:]:
    print(f"  u{u:<4d} cut {Hh[cut, u].mean():5.1f}/{(Hh[cut, u] > 1).mean():.2f}  held {Hh[~cut, u].mean():5.1f}/{(Hh[~cut, u] > 1).mean():.2f}  AUC {a:.2f}")
print("\ncut rows (call ep x choice):", " ".join(f"c{r[0]}e{r[1]}x{r[2]}:{SHORT[r[6]]}" for r in recs if not r[3]))
for c in (0, 1):
    w = weights(c)
    print(f"\nW9 (call {c} weights) rows noop/RB/RAB for units 447,153,122,429,322,446,148:")
    for u in (447, 153, 122, 429, 322, 446, 148):
        print(f"  u{u}: noop {w['9.weight'][0, u]:+.3f} R {w['9.weight'][1, u]:+.3f} RA {w['9.weight'][2, u]:+.3f} RB {w['9.weight'][3, u]:+.3f} RAB {w['9.weight'][4, u]:+.3f} A {w['9.weight'][5, u]:+.3f} U {w['9.weight'][11, u]:+.3f}")
