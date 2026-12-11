import numpy as np, sys
w = dict(np.load("base.npz")); t = dict(np.load("log/calls/000/trace.npz"))
H = t["hidden"].astype(np.float32); d = w["9.weight"][1] - w["9.weight"][0]
x = t["x_before"]; q = t["q"]; dq = q[:, 1] - q[:, 0]
top = np.load("work/top_000.npy")
lo, hi = int(sys.argv[1]), int(sys.argv[2])
units = [int(u) for u in sys.argv[3].split(",")]
ground = top >= 64
print("on-ground only; mean activation per 7px bin")
print("  x     n   dq   " + " ".join(f"{u:>6d}" for u in units))
for b in range(lo, hi, 7):
    m = ground & (x >= b) & (x < b + 7)
    if m.sum() == 0: continue
    print(f"{b:5d} {m.sum():3d} {dq[m].mean():+5.2f} " + " ".join(f"{H[m, u].mean():6.2f}" for u in units))
print("d:            " + " ".join(f"{d[u]:+6.2f}" for u in units))
