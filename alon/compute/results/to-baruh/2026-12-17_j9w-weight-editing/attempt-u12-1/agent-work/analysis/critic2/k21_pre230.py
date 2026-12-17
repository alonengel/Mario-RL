"""Unit 230 (source of E4) by region, calls 0-4: how much room is there between the regions where Left must stay
(before pipe 3: the pipe-2 apex brakes at x 586-640 and the gap 2-3) and the pipe-4 crossing braking (x 898-960) that
precedes the short landings and the pit-1 F2 deaths?
Prints per call: max pre230 at x < 200 (start), 200-586, 586-641 (pipe 2), 641-736 (gap 2-3); at greedy-Left rows of
those regions; and, for every pipe-4 crossing (x 898-960, airborne or on the pipe top, try3 greedy Left), the pre230 of
the FIRST greedy-Left row and of all greedy-Left rows.
Usage: python work/analysis/critic2/k21_pre230.py"""
import numpy as np

from k00_lib import load, HL

firsts, alls = [], []
for call in range(5):
    d = load(call)
    p = d["pre3"][:, 230].astype(np.float64)
    q = d["Q_try3"].astype(np.float64) if call == 4 else d["Q_try2"].astype(np.float64)
    g = q.argmax(1)
    x = d["x_before"]
    nr = ~d["random"]
    parts = []
    for lo, hi, nm in ((0, 200, "start"), (200, 586, "G1-pipe1"), (586, 641, "pipe2"), (641, 736, "gap2-3")):
        m = (x >= lo) & (x < hi)
        ml = m & nr & HL[g]
        parts.append(f"{nm} max {p[m].max():.2f} (greedy-Left rows {ml.sum()}, max {p[ml].max() if ml.any() else float('nan'):.2f})")
    print(f"call {call} ({'try3' if call == 4 else 'try2'} greedy): " + "; ".join(parts))
    for ep in range(30):
        m = np.flatnonzero((d["episode"] == ep) & (x >= 898) & (x < 960) & nr & HL[g])
        if len(m):
            firsts.append(p[m[0]])
            alls.extend(p[m])
            print(f"     e{ep:2d} pipe-4 greedy-Left rows {len(m)}: x {list(x[m])} pre230 {[round(v, 1) for v in p[m]]}")
firsts, alls = np.array(firsts), np.array(alls)
print(f"\npipe-4 crossings: first greedy Left pre230: n {len(firsts)}, quartiles {np.quantile(firsts, [.25, .5, .75]).round(2)}, "
      f"share > 31: {(firsts > 31).mean():.2f}, > 29.5: {(firsts > 29.5).mean():.2f}, > 27: {(firsts > 27).mean():.2f}")
print(f"all greedy-Left rows: n {len(alls)}, share > 31: {(alls > 31).mean():.2f}, > 29.5: {(alls > 29.5).mean():.2f}, "
      f"> 27: {(alls > 27).mean():.2f}")
