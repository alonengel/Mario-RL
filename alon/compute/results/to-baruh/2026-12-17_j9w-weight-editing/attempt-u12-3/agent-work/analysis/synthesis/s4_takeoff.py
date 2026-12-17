"""Fresh ground presses (HIGH/MID) and the decision right after: who wins, which units drive the A-hold vs release.
Also: early-ascent statistics of candidate 'just took off' units over all jumps."""
import numpy as np
from syn_common import load, NAMES, HAS_A

d = load()
rows, h, q = d["rows"], d["h"], d["q"]
ri = {r: i for i, r in enumerate(rows)}
W9 = d["w"]["9.weight"].astype(np.float64)
b9 = d["w"]["9.bias"].astype(np.float64)
ep, x, act, prev, ph = d["ep"], d["x"], d["act"], d["prev"], d["phase"]

def rowof(e, p):
    rr = np.flatnonzero(ep == e)
    return rr[p]

# fresh ground presses: phase G at r, act has A, prev no A, next row exists
cases = {"fail-noopcut ep1": (1, 60), "fail-noopcut ep13": (13, 57), "ok ep9": None, "ok ep20": None, "ok ep21": None}
# find the presses near x 660-690 in eps 23, 9, 20, 21, 10
for e in (23, 9, 20, 21, 10, 1, 13):
    rr = np.flatnonzero(ep == e)
    for r in rr:
        if 655 <= x[r] <= 695 and HAS_A[act[r]] and not HAS_A[prev[r]] and prev[r] >= 0:
            print(f"ep {e} pos {r - rr[0]} x {x[r]} act {NAMES[act[r]]} phase {ph[r]} -> next acts:",
                  " ".join(NAMES[act[k]] + ('*' if d['rnd'][k] else '') for k in range(r + 1, min(r + 8, rr[-1] + 1))))
U2 = [153, 448, 228, 70, 258, 189, 93, 20, 181, 447, 280, 37, 339, 230, 322, 335, 244, 89, 227, 129]
print("\nrow after the press: Q rel max for noop/RAB/RA/A/up and units")
for (e, p) in [(1, 61), (13, 58), (23, None), (9, None), (20, None), (21, None)]:
    rr = np.flatnonzero(ep == e)
    if p is None:
        # first fresh press in 655-695 then +1
        for r in rr:
            if 655 <= x[r] <= 695 and HAS_A[act[r]] and not HAS_A[prev[r]]:
                p = r - rr[0] + 1
                break
    r = rr[p]
    i = ri[r]
    qq = q[i]
    print(f"ep {e} pos {p} x {x[r]} ph {ph[r]} act {NAMES[act[r]]} Qmax {qq.max():.1f} | " +
          " ".join(f"{NAMES[a]}:{qq[a]-qq.max():+.2f}" for a in (0, 2, 4, 3, 5, 11)))
    print("    units: " + " ".join(f"{u}:{h[i,u]:.1f}" for u in U2 if h[i, u] > 0.5))
    # contributions noop - RAB
    c = h[i] * (W9[0] - W9[4])
    top = np.argsort(-np.abs(c))[:8]
    print("    noop-RAB contrib: bias %+.2f " % (b9[0] - b9[4]) + " ".join(f"{u}:{c[u]:+.2f}" for u in top))
# early ascent: for all jumps (fresh press on ground, policy or random) with Qmax>20, units at press+1, press+2
print("\nunit means at decisions after a fresh ground press (Qmax>20 at press), vs DOWN and GROUND rows with Qmax>20")
qmax_rec = d["qrec"].max(1)
pr = [r for r in range(d["n"]) if ph[r] == 0 and HAS_A[act[r]] and prev[r] >= 0 and not HAS_A[prev[r]] and qmax_rec[r] > 20]
print("n presses", len(pr))
UU = [153, 448, 228, 70, 258, 20, 189, 93, 447, 89, 227, 181, 339, 230, 37]
for k in (1, 2, 3, 5, 7):
    sel = [ri[r + k] for r in pr if r + k < d["n"] and ep[r + k] == ep[r] and (r + k) in ri]
    print(f"press+{k} n={len(sel)} " + " ".join(f"{u}:{h[sel, u].mean():5.1f}" for u in UU))
for name, s in (("DOWN", (ph == 2) & (qmax_rec > 20)), ("GROUND", (ph == 0) & (qmax_rec > 20))):
    sel = [ri[r] for r in np.flatnonzero(s) if r in ri]
    print(f"{name:8s} n={len(sel)} " + " ".join(f"{u}:{h[sel, u].mean():5.1f}" for u in UU))
