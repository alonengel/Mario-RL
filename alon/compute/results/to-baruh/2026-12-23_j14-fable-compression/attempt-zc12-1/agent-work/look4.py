import sys, numpy as np
sys.path.insert(0, "work")
from util import *
np.set_printoptions(linewidth=260, suppress=True, precision=1)
t = load_trace(0)
ep, x, code = t["episode"], t["x_before"], t["hidden"][:, :32]
# running-max x per episode = proxy for scroll (camera never goes back)
far = [e for e in range(30) if x[ep == e].max() > 650]
print("episodes beyond 650:", far)
for x0 in (150, 200, 250, 300, 400, 434, 500, 560, 594, 650, 700):
    rows = []
    for e in far:
        m = np.flatnonzero(ep == e)
        j = m[np.abs(x[m] - x0).argmin()]
        rows.append((e, x[j], t["step"][j], code[j]))
    C = np.array([r[3] for r in rows])
    print(f"x0={x0}: xs={[int(r[1]) for r in rows]}  mean pairwise dist {np.mean([np.linalg.norm(a-b) for a in C for b in C]):.2f}  norm {np.linalg.norm(C,axis=1).mean():.2f}")
    print("   per-dim spread (std across episodes):", C.std(0))
    print("   mean code:", C.mean(0))
