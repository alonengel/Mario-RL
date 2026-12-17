"""Which conv channels / positions drive the stuck units (W7 rows x mean features)."""
import numpy as np
from common import load, NAMES

np.set_printoptions(precision=2, suppress=True, linewidth=200)
d = load(with_feat=True)
H, q, x, F = d["H"], d["q"], d["x"], d["feat"]
w = d["w"]
W7, b7 = w["7.weight"], w["7.bias"]
mq = q.max(1)
stuck = mq < 5
normal = mq > 40
inter = (mq >= 5) & (mq <= 40)
Fs = F[stuck].astype(np.float32).mean(0)
Fn = F[normal].astype(np.float32).mean(0)
Fi = F[inter].astype(np.float32).mean(0)
# which conv features are on at all
print("feature activity: frac of 3136 features with mean>0 in stuck %.3f normal %.3f" % ((Fs > 0).mean(), (Fn > 0).mean()))
units = [322, 349, 137, 432, 379, 463, 367, 244, 335, 129]
for h in units:
    wr = W7[h].reshape(64, 7, 7)
    cs = (W7[h] * Fs).reshape(64, 7, 7)   # mean contribution in stuck states
    cn = (W7[h] * Fn).reshape(64, 7, 7)
    print(f"\n##### unit {h}: b7={b7[h]:.3f}  |W7 row|={np.linalg.norm(W7[h]):.3f}  pre(stuck mean)={cs.sum()+b7[h]:.2f}  pre(normal mean)={cn.sum()+b7[h]:.2f}")
    # spatial map of contribution difference stuck - normal, summed over channels
    diff = (cs - cn).sum(0)
    print("  spatial map (stuck - normal contribution, summed over channels), rows top->bottom:")
    for r in range(7):
        print("   ", " ".join(f"{v:6.2f}" for v in diff[r]))
    chd = (cs - cn).sum((1, 2))
    top = np.argsort(-np.abs(chd))[:6]
    print("  top channels by |stuck-normal| contribution:", ", ".join(f"c{c}:{chd[c]:.2f}" for c in top))
    # spatial map of contribution in stuck states
    m = cs.sum(0)
    print("  spatial map of stuck contribution:")
    for r in range(7):
        print("   ", " ".join(f"{v:6.2f}" for v in m[r]))
