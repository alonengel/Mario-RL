"""Margins (statistics only, no edits): how far the best non-A action is below the chosen max
 (i) at low-Q policy decisions at the pipe-3/4 base, (ii) at landings on flat ground in the zone with A held,
 (iii) at the decision before such landings; and the A-advantage while a successful jump is rising.
python work/analysis/pipe-zone/margins.py"""
import numpy as np

from pz import HAS_A, HERE, load_trace

t, res = load_trace(0)
mp = np.load(HERE / "mario_pos.npz")
Q, X, A, R, E = t["q"], t["x_before"], t["action"], t["random"], t["episode"]
top = mp["top"]
nonA = [a for a in range(12) if not HAS_A[a]]
withA = [a for a in range(12) if HAS_A[a]]


def gap(i):
    return Q[i].max() - Q[i, nonA].max()


base = np.flatnonzero(np.isin(X, [719, 720, 721, 722, 895, 896, 897, 898]) & (Q.max(1) < 5) & ~R)
g = np.array([gap(i) for i in base])
print(f"(i) low-Q base decisions n={len(base)}: max - best non-A: median {np.median(g):.2f} p75 {np.percentile(g, 75):.2f} "
      f"p90 {np.percentile(g, 90):.2f}  (best non-A is usually {np.bincount(Q[base][:, nonA].argmax(1)).argmax()} -> "
      f"{['noop', 'R', 'R+B', 'L', 'L+B', 'down', 'up'][np.bincount(Q[base][:, nonA].argmax(1)).argmax()]})")
land, prev = [], []
for e in range(30):
    rows = np.flatnonzero(E == e)
    for k in range(1, len(rows)):
        i, j = rows[k], rows[k - 1]
        x = int(X[i])
        if not (540 <= x <= 960) or 611 <= x <= 613 or 812 <= x <= 818:
            continue
        if np.isfinite(top[i]) and np.isfinite(top[j]) and top[j] <= 62 and top[i] >= 65 and HAS_A[A[i]] and HAS_A[A[j]]:
            land.append(i)
            prev.append(j)
gl = np.array([gap(i) for i in land])
gp = np.array([gap(i) for i in prev])
ql = np.array([Q[i].max() for i in land])
print(f"(ii) A-held landings n={len(land)}: Qmax median {np.median(ql):.1f}; max - best non-A: median {np.median(gl):.2f} "
      f"p75 {np.percentile(gl, 75):.2f} p90 {np.percentile(gl, 90):.2f}")
print(f"(iii) decision before those landings: max - best non-A: median {np.median(gp):.2f} p75 {np.percentile(gp, 75):.2f}")
# rising phase of successful running jumps (first 6 decisions after a ground press that cleared pipe 3/4)
succ = [(9, 64), (10, 271), (20, 81), (21, 87), (9, 80), (12, 206)]
adv = []
for e, p in succ:
    rows = np.flatnonzero(E == e)
    for k in range(p + 1, p + 7):
        i = rows[k]
        adv.append(Q[i, withA].max() - Q[i, nonA].max())
print(f"rising phase of 6 successful running jumps (decisions 1-6 after the press): best-A minus best-non-A "
      f"median {np.median(adv):.2f} min {np.min(adv):.2f}")
