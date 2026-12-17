"""Near-flips of the unit-122 A vote (E122) outside the post-pit-2 pair and the gap 3-4: rows of calls 0-4 where unit 122
is active, E122 does not decide, but A is within a small margin of the greedy action, i.e. where an unseen game could flip.
'Extra push needed' = (Q[greedy] - Q[A]) / h122 beyond the current 0.6 (A wins if h122 * extra > gap).
Lists by zone the rows with extra push needed < 0.5 per unit, with state, A held before and the greedy action.
Usage: python work/analysis/critic2/k16_e122_margins.py"""
import numpy as np

from k00_lib import load, SH, HA, ZNAMES, state_str

for call in range(5):
    d = load(call)
    h = np.maximum(d["pre3"].astype(np.float64), 0)
    q3 = d["Q_try3"].astype(np.float64)
    g = q3.argmax(1)
    act = (h[:, 122] > 0.5) & ~d["random"] & (g != 5)
    gap = q3[np.arange(len(g)), g] - q3[:, 5]
    need = gap / np.maximum(h[:, 122], 1e-9)
    print(f"\n===== call {call}: rows with h122 > 0.5 and greedy != A: {act.sum()}")
    zc = {}
    for i in np.flatnonzero(act):
        z = ZNAMES[d["zone"][i]]
        zc.setdefault(z, []).append(need[i])
    for z, v in zc.items():
        v = np.array(v)
        print(f"   {z:8s} n {len(v):3d}: extra push needed per unit: min {v.min():.2f}, q10 {np.quantile(v, .1):.2f}, "
              f"median {np.median(v):.2f}; < 0.5: {(v < 0.5).sum()}")
    close = np.flatnonzero(act & (need < 0.5) & ~np.isin(d["zone"], [ZNAMES.index("PAIR"), ZNAMES.index("GAP34")]))
    for i in close:
        print(f"      e{d['episode'][i]:2d} s{d['step'][i]:3d} x{d['x_before'][i]:5d} {ZNAMES[d['zone'][i]]:7s} "
              f"{state_str(d, i):4s} Ap{d['a_held_prev'][i]:2d} greedy {SH[g[i]]} (holds A: {bool(HA[g[i]])}) "
              f"h122 {h[i,122]:.2f} gap {gap[i]:.2f} need {need[i]:.2f}")
