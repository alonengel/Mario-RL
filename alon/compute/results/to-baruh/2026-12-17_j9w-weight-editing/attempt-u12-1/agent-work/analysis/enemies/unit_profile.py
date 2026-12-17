"""Profile hidden units over x position and vertical state (all recorded rows).
Usage: python work/analysis/enemies/unit_profile.py U1,U2,..."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, NAMES  # noqa: E402

np.set_printoptions(precision=2, suppress=True, linewidth=220)
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
w = base()
W9 = w["9.weight"].astype(np.float64)
Wc = W9 - W9.mean(0, keepdims=True)
H = tr["hidden"].astype(np.float32)
xb = tr["x_before"]
units = [int(u) for u in sys.argv[1].split(",")]
bins = [0, 150, 240, 270, 310, 360, 450, 560, 600, 640, 700, 740, 800, 860, 920, 1100, 1300, 3200]
og, air, stuck = z["on_ground"], z["airborne"], z["qmax"] < 5
for u in units:
    print(f"unit {u}: W9 centred:", " ".join(f"{NAMES[a]}={Wc[a,u]:+.2f}" for a in range(12)))
    line_g, line_a = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (xb >= lo) & (xb < hi)
        g, a_ = m & og & ~stuck, m & air & ~stuck
        line_g.append(f"{lo}-{hi}:{H[g,u].mean() if g.any() else float('nan'):.1f}({g.sum()})")
        line_a.append(f"{lo}-{hi}:{H[a_,u].mean() if a_.any() else float('nan'):.1f}({a_.sum()})")
    print("  ground (non-stuck):", " ".join(line_g))
    print("  air    (non-stuck):", " ".join(line_a))
    print(f"  stuck states mean {H[stuck,u].mean():.2f}  non-stuck mean {H[~stuck,u].mean():.2f}  frac>0 non-stuck {(H[~stuck,u]>0).mean():.2f}")
