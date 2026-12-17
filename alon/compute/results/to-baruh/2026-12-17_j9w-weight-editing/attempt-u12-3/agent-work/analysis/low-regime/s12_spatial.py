"""Where on the 7x7 conv grid do the low-regime units get their input? Mean contribution of each grid cell
(sum over 64 channels of feat * W7[u]) to the pre-activation, for several row groups. Uses the float16 feature cache.
Grid cell (r, c) sees picture rows/cols 8r..8r+35 / 8c..8c+35."""
import numpy as np

from lr_common import HERE, ROOT, basic, regime

d = basic()
z = np.load(ROOT / "work" / "cache" / "feat_000.npz")
frows, feat = z["rows"], z["feat"]
sub = np.load(HERE / "sub.npy", allow_pickle=False)[frows]
g = np.load(HERE / "geometry.npz")
reg = regime(d["qmax"])[frows]
x = d["x"][frows]
W7 = d["w"]["7.weight"].astype(np.float32)
b7 = d["w"]["7.bias"].astype(np.float32)
groups = {
    "low/pipe-base(p3)": (reg == "low") & (sub == "pipe") & (np.abs(x - 722) <= 2),
    "low/edge(p3 screen)": (reg == "low") & (sub == "edge") & (x < 640),
    "low/edge(p4 screen)": (reg == "low") & (sub == "edge") & (x > 790),
    "high(all)": reg == "high",
}
for u in (349, 367, 322, 432, 137, 463):
    print(f"\n===== unit {u}: bias {b7[u]:.2f}")
    Wu = W7[u].reshape(64, 7, 7)
    for name, m in groups.items():
        f = feat[m].astype(np.float32).reshape(-1, 64, 7, 7)
        cmap = (f * Wu).sum(1).mean(0)
        pre = cmap.sum() + b7[u]
        print(f"  {name:22s} n={m.sum():5d} mean pre-act {pre:6.2f}; cell map (rows top->bottom):")
        for r in range(7):
            print("      " + " ".join(f"{v:6.2f}" for v in cmap[r]))
