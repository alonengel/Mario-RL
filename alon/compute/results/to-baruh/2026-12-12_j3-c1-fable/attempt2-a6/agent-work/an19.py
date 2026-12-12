import numpy as np, sys
sys.path.insert(0, "work")
from goomba_det import goomba_cols
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = sys.argv[1] if len(sys.argv) > 1 else "000"
t = np.load(f"log/calls/{call}/trace.npz")
x = t["x_before"]; q = t["q"]; dq = q[:,1]-q[:,0]; a = t["action"]; P = t["picture"]; rnd = t["random"]
h = np.load(f"work/h_{call}.npy")
near = np.array([min([c for c in goomba_cols(p) if c >= 44], default=-1) for p in P])
np.save(f"work/near_{call}.npy", near)
print("nearest goomba col ahead -> on-ground frames (h<=1): n, mean dq, frac dq>0 | all frames: n, mean dq, frac dq>0")
for lo in range(44, 84, 3):
    m = (near >= lo) & (near < lo + 3)
    g = m & (h >= 0) & (h <= 1)
    print(f"  col {lo}-{lo+2}: ground n {g.sum():4d} dq {dq[g].mean() if g.any() else 0:+.2f} jump {np.mean(dq[g] > 0) if g.any() else 0:.2f} | all n {m.sum():4d} dq {dq[m].mean():+.2f} jump {np.mean(dq[m] > 0):.2f}")
m = near < 0; g = m & (h >= 0) & (h <= 1)
print(f"  no goomba: ground n {g.sum()} dq {dq[g].mean():+.2f} jump {np.mean(dq[g] > 0):.2f} | all n {m.sum()} dq {dq[m].mean():+.2f} jump {np.mean(dq[m] > 0):.2f}")
