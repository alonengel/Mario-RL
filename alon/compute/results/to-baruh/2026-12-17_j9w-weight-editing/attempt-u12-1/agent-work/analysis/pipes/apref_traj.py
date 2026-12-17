"""a_pref (best Q among A actions - best Q among non-A actions) along the first decisions of each jump.
Usage: python apref_traj.py CALL
Prints, for jumps whose pipe ahead is p3/p4 (and that reach the pipe zone), the a_pref at take-off + k, k=0..9,
with the action taken (lower case = random). Then the aggregate: fraction of jumps that still hold A at
take-off + k, split by region, and the distribution of a_pref at take-off + 1."""
import sys
import numpy as np
from common import load, SHORT, HOLDS_A, HERE

call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
res, tr, z = load(call)
J = dict(np.load(HERE / f"jumps_{call:03d}.npz"))
ep, st, act, rnd = tr["episode"], tr["step"], tr["action"], tr["random"]
n = len(ep)


def traj(i, K=10):
    out = []
    for k in range(K):
        j = i + k
        if j >= n or ep[j] != ep[i] or st[j] != st[i] + k:
            break
        out.append(j)
    return out


print("Jumps towards p3/p4 (outcome cleared/blocked/died), a_pref at take-off+k  [action, * = random]")
for t in range(len(J["i"])):
    if J["pipe"][t] not in ("p3", "p4") or J["outcome"][t] not in ("cleared", "blocked", "died"):
        continue
    i = J["i"][t]
    rows = traj(i)
    s = " ".join(f"{z['a_pref'][j]:+6.2f}{SHORT[act[j]]:>3s}{'*' if rnd[j] else ' '}{'g' if z['on_ground'][j] and k>0 else ' '}"
                 for k, j in enumerate(rows))
    print(f"{J['pipe'][t]} ep {J['ep'][t]:2d} s {J['step'][t]:4d} x0 {J['x0'][t]:4d} dx {J['dx0'][t]:3.0f} hold {J['n_hold'][t]:2d} "
          f"{J['outcome'][t]:8s}| {s}")

# aggregate over all jumps that take off from the ground (row0 >= 66)
print("\nAll ground take-offs: fraction still holding A at take-off+k (k = 1..8), by take-off x region")
regions = [(0, 300), (300, 448), (448, 608), (608, 736), (640, 722), (736, 912), (840, 898), (912, 4000)]
for lo, hi in regions:
    sel = [t for t in range(len(J["i"])) if lo <= J["x0"][t] < hi and J["row0"][t] >= 66 and J["rise"][t] >= 3]
    if not sel:
        continue
    fr = []
    for k in range(1, 9):
        fr.append(np.mean([J["n_hold"][t] > k for t in sel]))
    h = np.array([J["n_hold"][t] for t in sel])
    print(f"  x {lo:4d}-{hi:4d}: n {len(sel):3d}  P(hold>k) " + " ".join(f"{f:.2f}" for f in fr)
          + f" | hold==1: {np.mean(h == 1):.2f}  median hold {np.median(h):.0f}")

print("\nGreedy (non-random) decision at take-off+1 (Mario rising): a_pref distribution")
for lo, hi in regions:
    vals, acts = [], []
    for t in range(len(J["i"])):
        if not (lo <= J["x0"][t] < hi and J["row0"][t] >= 66 and J["rise"][t] >= 3):
            continue
        j = J["i"][t] + 1
        if j < n and ep[j] == J["ep"][t] and not rnd[j]:
            vals.append(z["a_pref"][j])
            acts.append(act[j])
    if not vals:
        continue
    v = np.array(vals)
    a = np.bincount(np.array(acts), minlength=12)
    print(f"  x {lo:4d}-{hi:4d}: n {len(v):3d} A-held {np.mean(v > 0):.2f} | a_pref quartiles "
          f"{np.percentile(v, 25):+.2f} {np.median(v):+.2f} {np.percentile(v, 75):+.2f} | "
          + " ".join(f"{SHORT[k]}:{a[k]}" for k in range(12) if a[k]))
