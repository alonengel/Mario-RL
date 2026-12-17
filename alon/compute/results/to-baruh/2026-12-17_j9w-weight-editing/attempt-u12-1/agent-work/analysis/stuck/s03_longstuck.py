"""Long-stuck episodes: x / posture statistics, A-release events and what follows them.
Usage: python work/analysis/stuck/s03_longstuck.py
For each long-stuck episode (3, 4, 15, 28 at pipe 2, 24 at pipe 4) prints
 - how it entered (first stuck step, the 15 decisions around entry),
 - x histogram in the stuck phase, posture (feet row) histogram,
 - each 'A release' (a decision without A after >=1 decision with A) and the next 12 decisions (x, feet row)."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call  # noqa: E402

SHORT = ["0", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "dn", "up"]
HOLDS_A = np.isin(np.arange(12), [2, 4, 5, 7, 9])
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
ep, st, xb, act, rnd = tr["episode"], tr["step"], tr["x_before"], tr["action"], tr["random"]
feet = z["mario_row_bottom"]
qmax = tr["q"].max(1)
for e in [3, 4, 15, 28, 24]:
    m = np.flatnonzero(ep == e)
    s = qmax[m] < 5
    first = np.flatnonzero(s)[0]
    print(f"=== ep {e}: first stuck step {st[m[first]]} x {xb[m[first]]}; stuck rows {s.sum()} of {len(m)}")
    seg = m[first:]
    xs = xb[seg]
    h = np.bincount(xs)
    top = np.argsort(-h)[:8]
    print("  x mode counts:", {int(x): int(h[x]) for x in top if h[x]})
    print("  x ranges: <640", (xs < 640).sum(), " 640-700", ((xs >= 640) & (xs < 700)).sum(), " 700-730", ((xs >= 700) & (xs < 730)).sum(),
          " 730-800", ((xs >= 730) & (xs < 800)).sum(), " 800-860", ((xs >= 800) & (xs < 860)).sum(), " 860-900", ((xs >= 860) & (xs <= 900)).sum())
    fh = np.bincount(np.clip(feet[seg], 0, 84) + 1, minlength=86)
    print("  feet rows (top 6):", {int(r - 1): int(fh[r]) for r in np.argsort(-fh)[:6]})
    # action counts by greedy/random, and holds-A fraction
    a = act[seg]
    print("  policy actions:", {SHORT[k]: int(c) for k, c in enumerate(np.bincount(a[~rnd[seg]], minlength=12)) if c},
          " random:", int(rnd[seg].sum()))
    print("  frac of decisions holding A:", f"{HOLDS_A[a].mean():.3f}", " policy only:", f"{HOLDS_A[a[~rnd[seg]]].mean():.3f}")
    # A releases: decision k without A, previous decision with A
    rel = [k for k in range(1, len(seg)) if (not HOLDS_A[a[k]]) and HOLDS_A[a[k - 1]]]
    print(f"  A-release events: {len(rel)} (random {sum(rnd[seg[k]] for k in rel)}, policy {sum(not rnd[seg[k]] for k in rel)})")
    # what happens after: does the next decision press A (jump start)? max height reached, x change after 15 decisions
    jumps = 0
    rows_out = []
    for k in rel:
        nxt = k + 1
        if nxt >= len(seg):
            continue
        # count consecutive non-A after release
        j = k
        while j + 1 < len(seg) and not HOLDS_A[a[j + 1]]:
            j += 1
        press = j + 1 if j + 1 < len(seg) else None
        win = seg[k:min(len(seg), k + 16)]
        minfeet = feet[win][feet[win] >= 0].min() if (feet[win] >= 0).any() else -1
        rows_out.append((st[seg[k]], xb[seg[k]], feet[seg[k]], "".join(f"{SHORT[v]}{'*' if r else ''} " for v, r in zip(act[win], rnd[win])),
                         xb[win].max(), xb[win][-1], minfeet))
    for r in rows_out[:60]:
        print(f"   rel step {r[0]:4d} x {r[1]} feet {r[2]} | next16: {r[3]} | x max {r[4]} x end {r[5]} min feet {r[6]}")
