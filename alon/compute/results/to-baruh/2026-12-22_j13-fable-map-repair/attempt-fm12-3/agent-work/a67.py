"""Features for 'an ascending staircase starts 2-4 tiles ahead of Mario, who is on the ground' (cols 7-9).
Compared with: pipe/wall ahead at the same distances, nothing ahead, staircase directly ahead (dx 1), standing on stairs."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/pool5.npz"); c3, rows, mc, gr, S = z["c3"].astype(np.float32), z["rows"], z["mc"], z["gr"], z["S"]
r0, r1, r2, r3 = rows.T
ok = (rows >= 0).all(1)
N = len(S)
P = S[:, 3]
def stairs_at(i, dx):
    c = mc[i] + dx
    if c + 1 > 15: return False
    p = P[i]
    return p[10, c] == 1 and p[9, c] == 0 and p[9, c + 1] == 1 and p[10, c + 1] == 1 and (c + 2 > 15 or p[8, c + 1] == 0)
def wall_at(i, dx):
    c = mc[i] + dx
    if c > 15: return False
    p = P[i]
    return p[10, c] == 1 and p[9, c] == 1 and all(p[10, mc[i] + k] == 0 for k in range(1, dx))
onground = ok & gr & (r3 == 10) & (mc >= 7) & (mc <= 9)
st = {dx: np.array([onground[i] and stairs_at(i, dx) for i in range(N)]) for dx in (1, 2, 3, 4, 5)}
wl = {dx: np.array([onground[i] and wall_at(i, dx) for i in range(N)]) for dx in (1, 2, 3, 4)}
print("stairs ahead on ground, n by dx:", {k: int(v.sum()) for k, v in st.items()}, "| pipe-like wall ahead n by dx:", {k: int(v.sum()) for k, v in wl.items()})
target = st[2] | st[3] | st[4]
anyst = st[1] | st[2] | st[3] | st[4] | st[5]
neg_sets = {"wall dx1-4": wl[1] | wl[2] | wl[3] | wl[4], "ground, nothing": onground & ~anyst & ~(wl[1] | wl[2] | wl[3] | wl[4]), "stairs dx1": st[1], "elevated": ok & gr & (r3 < 10), "air": ok & ~gr}
tau = 0.3
A = c3 > tau
pos = A[target].mean(0)
neg = np.maximum.reduce([A[m].mean(0) for m in neg_sets.values()])
score = pos - 3 * neg
idx = np.argsort(-score.ravel())[:25]
print("feature | stairs dx 2-4 (by dx 2,3,4) | " + " | ".join(neg_sets) + " | stairs dx5")
for i in idx:
    k, R, C = np.unravel_index(i, score.shape)
    v = A[:, k, R, C]
    print(f" {k:2d}@({R},{C}) | {pos[k, R, C]:.2f} ({v[st[2]].mean():.2f} {v[st[3]].mean():.2f} {v[st[4]].mean():.2f}) | " + " | ".join(f"{v[m].mean():.3f}" for m in neg_sets.values()) + f" | {v[st[5]].mean():.2f}")
np.savez("work/stairs_masks.npz", target=target, st1=st[1], st2=st[2], st3=st[3], st4=st[4], st5=st[5], wall=wl[1] | wl[2] | wl[3] | wl[4], onground=onground)
