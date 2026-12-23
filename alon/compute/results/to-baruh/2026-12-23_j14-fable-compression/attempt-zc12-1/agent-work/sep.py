import sys, numpy as np
sys.path.insert(0, "work")
from util import *
from places import samples, template_at
np.set_printoptions(linewidth=250, suppress=True, precision=2)
call, ep, s, code = samples([0, 1, 2, 3])
g = call * 100 + ep
A = (s >= 92) & (s <= 124)          # start of the level (must stay "no A")
B = (s >= 1640) & (s <= 1672)       # 1536 px later (where I want A)
print("decisions: start", A.sum(), "games", len(np.unique(g[A])), "| later", B.sum(), "games", len(np.unique(g[B])))
gridA = np.arange(92, 125, 6.0); gridB = gridA + 1548
TA = np.array([template_at(v, call, ep, s, code, half=3.0)[0] for v in gridA])
# distance of every decision to the nearest template of its own place and of the other place (other place templates
# built without the decision's own game)
def dists(idx, own_grid, other_T):
    out = []
    for i in idx:
        skip = g == g[i]
        own = np.array([template_at(v, call, ep, s, code, half=3.0, skip=skip)[0] for v in own_grid])
        out.append((np.linalg.norm(own - code[i], axis=1).min(), np.linalg.norm(other_T - code[i], axis=1).min()))
    return np.array(out)
TB = np.array([template_at(v, call, ep, s, code, half=3.0)[0] for v in gridB])
iA = np.flatnonzero(A)[::9]; iB = np.flatnonzero(B)
dA = dists(iA, gridA, TB); dB = dists(iB, gridB, TA)
for name, d in (("start decisions", dA), ("later decisions", dB)):
    print(f"{name}: n {len(d)} | distance to own place: median {np.median(d[:,0]):.2f} p90 {np.percentile(d[:,0],90):.2f} max {d[:,0].max():.2f}"
          f" | to the look-alike place: median {np.median(d[:,1]):.2f} p10 {np.percentile(d[:,1],10):.2f} min {d[:,1].min():.2f}"
          f" | closer to the look-alike than to its own place: {(d[:,1] < d[:,0]).mean():.3f}")
print("gap own - other (negative = correctly closer to own): start p99 %.2f max %.2f | later p90 %.2f p99 %.2f max %.2f" % (
    np.percentile(dA[:,0]-dA[:,1], 99), (dA[:,0]-dA[:,1]).max(), np.percentile(dB[:,0]-dB[:,1], 90), np.percentile(dB[:,0]-dB[:,1], 99), (dB[:,0]-dB[:,1]).max()))
print("template distances start vs later (same offset):", np.linalg.norm(TA - TB, axis=1))
