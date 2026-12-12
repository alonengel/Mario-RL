"""Find clean on-ground Mario patches to build walk templates."""
import numpy as np
t = np.load("log/calls/000/trace.npz")
P = np.load("work/pos_000.npz")
pic, ep = t["picture"], t["episode"]
row, col, sc = P["row"], P["col"], P["score"]
n = len(ep)
good = (sc > 0.86) & (row < 62)
cref = np.full(n, -1)
for i in range(n):
    lo, hi = max(0, i - 40), min(n, i + 41)
    m = good[lo:hi] & (ep[lo:hi] == ep[i])
    if m.sum() >= 3:
        cref[i] = int(np.median(col[lo:hi][m]))
patches = []
for i in range(n):
    c = cref[i]
    if c < 4 or sc[i] > 0.78:
        continue
    reg = pic[i, 58:73, c - 3:c + 9].astype(int)
    border_ok = (reg[:8] == 137).all() and (reg[:13, :2] == 137).all() and (reg[:13, -2:] == 137).all()
    if border_ok and (reg[8:] != 137).sum() >= 8:
        patches.append((i, reg[8:, 2:10]))
print("clean ground patches:", len(patches))
# cluster by exact content
keys = {}
for i, p in patches:
    keys.setdefault(p.tobytes(), []).append(i)
print("distinct:", len(keys))
for k, v in sorted(keys.items(), key=lambda kv: -len(kv[1]))[:8]:
    p = np.frombuffer(k, dtype=int).reshape(7, 8)
    print("count", len(v), "example idx", v[0], "x", t["x_before"][v[0]])
    for r in p:
        print("   " + " ".join(f"{x:3d}" for x in r))
np.save("work/walk_patches.npy", np.array([p for _, p in patches]))
