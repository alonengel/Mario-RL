"""Contrasts inside the low regime that a conditional low-regime preference could use (statistics only):
1. static left edge vs static pipe base (same screens: pipe-3 and pipe-4 screens), units with the largest mean difference
2. within low rows: frames changing (d3 > 1.5) vs settled (d3 < 0.5), per sub-situation, for the key units and Q gaps
"""
import numpy as np

from lr_common import HERE, basic, regime

d = basic()
g = np.load(HERE / "geometry.npz")
sub = np.load(HERE / "sub.npy", allow_pickle=False)
h, x, q = d["h"], d["x"], d["q"]
low = regime(d["qmax"]) == "low"
d3 = g["d3"]
static = d3 < 0.6
edge3 = low & (sub == "edge") & (x < 640) & static
base3 = low & (sub == "pipe") & (np.abs(x - 722) <= 2) & static
edge4 = low & (sub == "edge") & (x > 790) & static
base4 = low & (sub == "pipe") & (np.abs(x - 898) <= 2) & static
print("n: edge3", edge3.sum(), "base3", base3.sum(), "edge4", edge4.sum(), "base4", base4.sum())
for name, a, b in (("pipe-3 screen", edge3, base3), ("pipe-4 screen", edge4, base4)):
    diff = h[a].mean(0) - h[b].mean(0)
    o = np.argsort(diff)
    print(f"\n{name}: units higher at the PIPE BASE than at the static left edge: " +
          " ".join(f"u{u}:{h[b, u].mean():.1f}/{h[a, u].mean():.1f}" for u in o[:8]))
    print(f"{name}: units higher at the LEFT EDGE than at the pipe base: " +
          " ".join(f"u{u}:{h[a, u].mean():.1f}/{h[b, u].mean():.1f}" for u in o[::-1][:8]))
U = [349, 367, 137, 432, 463, 322, 379, 335, 244, 129, 148, 446]
print("\nlow rows by sub-situation and frame change d3 (mean activations; Q gaps relative to the row max)")
print("sub          d3bin      n   " + " ".join(f"u{u:<4d}" for u in U) + "  RAB-max  RB-max")
for s in ("pipe", "edge", "retreat-move", "other"):
    for lo_, hi_ in ((0, 0.5), (0.5, 1.5), (1.5, 99)):
        m = low & (sub == s) & (d3 >= lo_) & (d3 < hi_)
        if m.sum() < 5:
            continue
        qm = q[m].max(1)
        print(f"{s:12s} {lo_:3.1f}-{hi_:<4.1f} {m.sum():5d}  " + " ".join(f"{h[m, u].mean():5.1f}" for u in U)
              + f"  {np.mean(q[m, 4] - qm):6.2f}  {np.mean(q[m, 3] - qm):6.2f}")
