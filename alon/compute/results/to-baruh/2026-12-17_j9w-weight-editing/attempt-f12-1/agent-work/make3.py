import numpy as np, sys
src = sys.argv[1] if len(sys.argv) > 1 else "work/try2.npz"
dst = sys.argv[2] if len(sys.argv) > 2 else "work/try3.npz"
base = dict(np.load("base.npz"))
w = dict(np.load(src))
W7, b7, W9 = w["7.weight"], w["7.bias"], w["9.weight"]
dead = np.flatnonzero(np.linalg.norm(base["7.weight"], axis=1) < 1.0)
ua, ub, uc, ud = [int(v) for v in dead[:4]]
print("spare (dead) hidden units used:", ua, ub, uc, ud)
r122, c122 = base["7.weight"][122].astype(np.float64), float(base["7.bias"][122])
r132, c132 = base["7.weight"][132].astype(np.float64), float(base["7.bias"][132])
# danger present: ua - ub = clip(3*(p122-10), 0, 12)
W7[ua] = (3*r122).astype(np.float32); b7[ua] = np.float32(3*c122 - 30)
W7[ub] = (3*r122).astype(np.float32); b7[ub] = np.float32(3*c122 - 42)
# late: value unit 132 has collapsed while the goomba is close:  2*p122 - p132 - 40
W7[uc] = (2*r122 - r132).astype(np.float32); b7[uc] = np.float32(2*c122 - c132 - 40)
# very close: p122 - 23.5
W7[ud] = r122.astype(np.float32); b7[ud] = np.float32(c122 - 23.5)
for u in (ua, ub, uc, ud):
    W9[:, u] = 0
G1 = 4.5
W9[3, ua] = np.float32(G1/12); W9[3, ub] = np.float32(-G1/12)
W9[3, uc] = np.float32(-1.5);  W9[4, uc] = np.float32(1.0)
W9[4, ud] = np.float32(2.0)
for k in w: assert w[k].dtype == np.float32, k
np.savez(dst, **w)
for k in w:
    d = (w[k] != base[k]).sum()
    if d: print(k, "entries changed vs base:", int(d))
