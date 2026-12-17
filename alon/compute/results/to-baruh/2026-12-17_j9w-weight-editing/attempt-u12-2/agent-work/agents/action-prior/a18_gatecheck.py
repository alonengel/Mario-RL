"""Per-location activation of gate units in stuck states, and the stuck decisions E2 does not flip."""
import numpy as np
from common import *

t = load_trace()
q, x, ep, st, act, rnd = t["q"], t["x_before"], t["episode"], t["step"], t["action"], t["random"]
feat, exact, idx = load_feat()
w0 = load_w()
Q0, H = q_from_feat(feat, w0)
cat = category(q.max(1))
g = ~rnd
M = margin(q)
gate = H[:, 349] + H[:, 322]
units = [349, 322, 432, 367, 379]
print("stuck states by episode: gate (H349+H322) p5/p50, other stuck units p50, margin M p90")
for e in np.unique(ep[cat == 0]):
    mm = (cat == 0) & (ep == e)
    if mm.sum() < 3:
        continue
    print(f"  ep {e:2d} n={mm.sum():4d} x~{np.bincount(x[mm]).argmax():4d}: gate p5 {np.percentile(gate[mm],5):5.1f} p50 {np.median(gate[mm]):5.1f} | " +
          " ".join(f"{u}:{np.median(H[mm,u]):4.1f}" for u in units[2:]) + f" | M p90 {np.percentile(M[mm & g],90) if (mm&g).sum() else 0:.2f}")
shift = 0.04 * gate
unfl = g & (cat == 0) & (M > 0) & (M >= shift)
print("\nunflipped stuck non-right decisions under E2:", unfl.sum())
for e in np.unique(ep[unfl]):
    mm = unfl & (ep == e)
    print(f"  ep {e:2d}: n={mm.sum():3d} x range {x[mm].min()}-{x[mm].max()}  M p50 {np.median(M[mm]):.2f} shift p50 {np.median(shift[mm]):.2f}")
# gate in normal/interm states: distribution
for cc in (2, 1):
    mm = cat == cc
    print(f"{CATN[cc]}: gate frac>0 {np.mean(gate[mm]>0):.2f}, p50 {np.median(gate[mm]):.1f}, p90 {np.percentile(gate[mm],90):.1f}, p99 {np.percentile(gate[mm],99):.1f}")
# where are normal states with gate>10?
mm = (cat == 2) & (gate > 10)
print("normal states with gate>10:", mm.sum(), " x values:", np.unique(x[mm] // 50 * 50, return_counts=True))
