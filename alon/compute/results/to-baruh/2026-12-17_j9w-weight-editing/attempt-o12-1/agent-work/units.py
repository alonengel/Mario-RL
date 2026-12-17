import numpy as np, sys
sys.path.insert(0, "work")
from common import *
np.set_printoptions(precision=2, suppress=True, linewidth=220)
call = "000"
t, r = load_trace(call)
w = dict(np.load("base.npz"))
F = np.load(f"work/F_{call}.npy"); ok = np.load(f"work/ok_{call}.npy")
Q, H = head(w, F)
x = t["x_before"]; mq = Q.max(1)
W9, b9 = w["9.weight"], w["9.bias"]
stuck = ok & (mq < 5) & (x >= 600) & (x < 660)
pipe3 = ok & (mq < 10) & (x >= 700) & (x < 730)
normal = ok & (mq > 60)
print("stuck", stuck.sum(), "pipe3", pipe3.sum(), "normal", normal.sum())
for name, m in [("stuck", stuck), ("pipe3", pipe3), ("normal", normal)]:
    print(name, "mean Q:", Q[m].mean(0), " active units:", (H[m] > 0).sum(1).mean(), " sum H:", H[m].sum(1).mean())
# per unit mean activation
hs, hp, hn = H[stuck].mean(0), H[pipe3].mean(0), H[normal].mean(0)
# contributions to RAB - LAB and RA - A in stuck
def contrib(m, a1, a2):
    c = H[m].mean(0) * (W9[a1] - W9[a2])
    return c
for (a1, a2) in [(4, 9), (2, 5), (3, 9), (1, 6), (2, 9)]:
    c = contrib(stuck, a1, a2)
    o = np.argsort(c)
    print(f"stuck: Q[{NAMES[a1]}]-Q[{NAMES[a2]}] = {c.sum() + b9[a1]-b9[a2]:.2f}; most negative units:",
          [(int(h), round(float(c[h]), 2)) for h in o[:8]], " most positive:", [(int(h), round(float(c[h]), 2)) for h in o[::-1][:5]])
for (a1, a2) in [(4, 9), (2, 5), (2, 9)]:
    c = contrib(pipe3, a1, a2)
    o = np.argsort(c)
    print(f"pipe3: Q[{NAMES[a1]}]-Q[{NAMES[a2]}] = {c.sum() + b9[a1]-b9[a2]:.2f}; most negative units:",
          [(int(h), round(float(c[h]), 2)) for h in o[:8]], " most positive:", [(int(h), round(float(c[h]), 2)) for h in o[::-1][:5]])
# units active in stuck relative to normal
ratio = (hs + 1e-3) / (hn + 1e-3)
o = np.argsort(-hs)
print("top units by mean act in stuck: (unit, stuck, pipe3, normal)")
for h in o[:25]:
    print(f"  {h:3d} stuck={hs[h]:.3f} pipe3={hp[h]:.3f} normal={hn[h]:.3f}  W9-adv:", (W9[:, h] - W9[:, h].mean()))
