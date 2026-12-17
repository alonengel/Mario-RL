import numpy as np, sys
sys.path.insert(0, "work")
from common import *
from mario_row import pipe_left
def mario_low(p, c0, c1):
    p = p.astype(int)
    band = p[14:71, c0:c1]
    rows = np.flatnonzero((np.abs(band - 137) > 8).any(1))
    return None if len(rows) == 0 else int(rows.max() + 14)
call = sys.argv[1]
t, r = load_trace(call)
w = dict(np.load(f"log/calls/{call}/weights.npz"))
F = np.load(f"work/F_{call}.npy"); ok = np.load(f"work/ok_{call}.npy")
Q, H = head(w, F)
ep, x = t["episode"], t["x_before"]
cand = np.flatnonzero(ok & (((x >= 718) & (x <= 723)) | ((x >= 893) & (x <= 899))) & (t["q"].max(1) < 30))
height = {}
for i in cand:
    p = t["picture"][i]; pl = pipe_left(p)
    if pl is None or pl < 10: continue
    mr = mario_low(p, pl - 7, pl - 2)
    if mr is not None: height[i] = mr
rise, fall, ground = [], [], []
for i, h in height.items():
    if (i - 1) in height and ep[i - 1] == ep[i]:
        d = h - height[i - 1]
        if 54 <= h <= 66:
            if d <= -2: rise.append(i)
            elif d >= 2: fall.append(i)
    if h >= 69: ground.append(i)
rise, fall, ground = map(np.array, (rise, fall, ground))
print("rising", len(rise), "falling", len(fall), "ground", len(ground))
mr_, mf_, mg_ = H[rise].mean(0), H[fall].mean(0), H[ground].mean(0)
d = mr_ - mf_
o = np.argsort(-np.abs(d))
print("units most different between rising and falling (mid height):")
for u in o[:15]:
    print(f"  u{u:3d} rise={mr_[u]:6.2f} fall={mf_[u]:6.2f} ground={mg_[u]:6.2f}  frac>0 rise={np.mean(H[rise,u]>0):.2f} fall={np.mean(H[fall,u]>0):.2f}")
np.save("work/rise_idx.npy", rise); np.save("work/fall_idx.npy", fall); np.save("work/ground_idx.npy", ground)
