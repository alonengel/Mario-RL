import numpy as np, sys
w = dict(np.load("base.npz")); t = dict(np.load("log/calls/000/trace.npz"))
H = t["hidden"].astype(np.float32); d = w["9.weight"][1] - w["9.weight"][0]
x = t["x_before"]; q = t["q"]; dq = q[:, 1] - q[:, 0]
feet = np.load("work/feet_000.npy")
lo, hi, step = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
units = [int(u) for u in sys.argv[4].split(",")]
mode = sys.argv[5] if len(sys.argv) > 5 else "ground"
sel = (feet >= 70) if mode == "ground" else (feet <= 67) if mode == "air" else np.ones(len(x), bool)
print(f"{mode}: mean activation per {step}px bin")
print("  x     n   dq   " + " ".join(f"{u:>6d}" for u in units))
for b in range(lo, hi, step):
    m = sel & (x >= b) & (x < b + step)
    if m.sum() == 0: continue
    print(f"{b:5d} {m.sum():3d} {dq[m].mean():+5.2f} " + " ".join(f"{H[m, u].mean():6.2f}" for u in units))
print("d:              " + " ".join(f"{d[u]:+6.2f}" for u in units))
