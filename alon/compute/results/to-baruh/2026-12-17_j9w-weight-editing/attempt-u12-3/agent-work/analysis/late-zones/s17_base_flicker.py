"""Settled pipe bases in call 001 (x within 1 px of 722 or 898, phase G, recorded Qmax <= 20, policy rows with A held
by the previous action): Q[R+A+B] - Q[R+B] and h367, and how much that gap changes from one decision to the next
(the 'flicker' that a near-tie would turn into release/press pairs). Also counts how the base stays ended."""
import numpy as np

from lz_common import HERE, HAS_A, SHORT, exact_hidden, load_trace, ep_rows

t, _ = load_trace(1)
rows, h, q = exact_hidden(1)
pos_of = {r: j for j, r in enumerate(rows)}
ph = np.load(HERE / "loc_001.npz")["phase"]
x = t["x_before"]
allg, allr, alld = [], [], []
for e in range(30):
    rr = ep_rows(t, e)
    runs = []
    cur = []
    for p, r in enumerate(rr):
        ok = (abs(x[r] - 722) <= 1 or abs(x[r] - 898) <= 1) and ph[r] == 0 and r in pos_of and q[pos_of[r]].max() <= 20
        if ok:
            cur.append(p)
        elif cur:
            runs.append(cur); cur = []
    if cur:
        runs.append(cur)
    for run in runs:
        if len(run) < 5:
            continue
        gaps = np.array([q[pos_of[rr[p]], 4] - q[pos_of[rr[p]], 3] for p in run])
        h367 = np.array([h[pos_of[rr[p]], 367] for p in run])
        d = np.diff(gaps)
        acts = [SHORT[t["action"][rr[p]]] + ("*" if t["random"][rr[p]] else "") for p in run]
        nxt = rr[run[-1] + 1] if run[-1] + 1 < len(rr) else None
        end = f"next x {x[nxt]} act {SHORT[t['action'][nxt]]}" if nxt is not None else "episode end"
        print(f"ep {e:2d} x {x[rr[run[0]]]} pos {run[0]}-{run[-1]} (n={len(run)}): RAB-RB median {np.median(gaps):.2f} "
              f"[{gaps.min():.2f},{gaps.max():.2f}], |step change| median {np.median(np.abs(d)):.2f} p90 {np.percentile(np.abs(d), 90):.2f}; "
              f"h367 median {np.median(h367):.1f}; ratio gap/h367 median {np.median(gaps / np.maximum(h367, 1e-6)):.3f}; "
              f"actions {dict(zip(*np.unique(acts, return_counts=True)))}; {end}")
        allg += list(gaps); allr += list(gaps / np.maximum(h367, 1e-6)); alld += list(np.abs(d))
print(f"\nALL settled-base rows: n={len(allg)}; RAB-RB median {np.median(allg):.2f} (p10 {np.percentile(allg, 10):.2f}, "
      f"p90 {np.percentile(allg, 90):.2f}); gap/h367 median {np.median(allr):.3f} (p10 {np.percentile(allr, 10):.3f}, "
      f"p90 {np.percentile(allr, 90):.3f}); |step change| median {np.median(alld):.2f} p75 {np.percentile(alld, 75):.2f}")
