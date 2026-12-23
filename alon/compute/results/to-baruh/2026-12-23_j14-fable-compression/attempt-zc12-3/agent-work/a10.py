import sys, numpy as np
sys.path.insert(0, "work")
from util import *
calls = [int(a) for a in sys.argv[1:]] or [0]
C, H, VY, SS, X, EP, AIR = [], [], [], [], [], [], []
for call in calls:
    t = load(call); S = np.load(f"work/S{call}.npy"); M = np.load(f"work/M{call}.npy")
    ep = t["episode"]; same = np.r_[False, ep[1:] == ep[:-1]]
    row = M[:, 0]; h = 67 - row
    vy = np.r_[0, row[1:] - row[:-1]]; vy[~same] = 0
    C.append(t["hidden"][:, :32]); H.append(h); VY.append(vy); SS.append(S); X.append(t["x_before"]); EP.append(ep + 100 * call)
C = np.concatenate(C); H = np.concatenate(H); VY = np.concatenate(VY); SS = np.concatenate(SS); X = np.concatenate(X); EP = np.concatenate(EP)
np.set_printoptions(linewidth=250, precision=2, suppress=True)
# scene bins: camera position in 3-px bins, only where the camera has started to move, and moving frames
ok = (SS > 5) & (H > -3) & (H < 40)
b = np.floor(SS / 3).astype(int)
rc = np.zeros_like(C); rh = np.zeros_like(H); rv = np.zeros_like(VY); use = np.zeros(len(H), bool)
for k in np.unique(b[ok]):
    m = ok & (b == k)
    if m.sum() >= 5 and len(np.unique(EP[m])) >= 4:
        rc[m] = C[m] - C[m].mean(0); rh[m] = H[m] - H[m].mean(); rv[m] = VY[m] - VY[m].mean(); use[m] = True
print("frames used", use.sum(), "of", len(H), " residual code std per dim:")
print(rc[use].std(0))
print("std of code overall:"); print(C.std(0))
def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9)
print("corr(residual code, residual height):"); print(np.array([corr(rc[use, d], rh[use]) for d in range(32)]))
print("slope (code change per 10 rows of height):"); print(np.array([10 * (rc[use, d] * rh[use]).sum() / (rh[use] ** 2).sum() for d in range(32)]))
print("corr(residual code, residual vy):"); print(np.array([corr(rc[use, d], rv[use]) for d in range(32)]))
print("slope (code change per 5 rows/decision of downward speed):"); print(np.array([5 * (rc[use, d] * rv[use]).sum() / (rv[use] ** 2).sum() for d in range(32)]))
