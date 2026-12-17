"""x-profile of given units (try1, exact, all valid rows of calls 0 and 1): per x bin, n rows, share active,
mean / p90 / max activation, split on-ground vs airborne. Usage: python work/analysis/late/l11_unit_profile.py U[,U...]"""
import sys
import numpy as np
from latelib import load, HERE

units = [int(u) for u in sys.argv[1].split(",")]
bins = [0, 100, 200, 260, 330, 420, 480, 560, 615, 680, 722, 740, 800, 860, 900, 960, 1010, 1060, 1110, 1150, 1180,
        1210, 1240, 1280, 1330, 1380, 1430, 1500, 1600, 1800]
X, H, G, Q = [], [], [], []
for call in (0, 1):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    r = c["rows"]
    X.append(tr["x_before"][r])
    H.append(c["h"][:, units])
    G.append(z["on_ground"][r])
    Q.append(c["q"].max(1))
X, H, G, Q = map(np.concatenate, (X, H, G, Q))
for k, u in enumerate(units):
    print(f"unit {u}: overall max {H[:, k].max():.1f}")
    print("  x bin      n   act%  mean   p90   max | ground mean  air mean (n air) | stuck(q<5) max")
    for a, b in zip(bins[:-1], bins[1:]):
        m = (X >= a) & (X < b)
        if not m.any():
            continue
        v = H[m, k]
        st = m & (Q < 5)
        print(f"  {a:4d}-{b:4d} {m.sum():5d} {100*(v>0).mean():5.1f} {v.mean():5.2f} {np.percentile(v,90):5.1f} {v.max():5.1f} |"
              f" {H[m & G, k].mean() if (m & G).any() else float('nan'):6.2f} {H[m & ~G, k].mean() if (m & ~G).any() else float('nan'):6.2f} ({(m & ~G).sum()})"
              f" | {H[st, k].max() if st.any() else 0:5.1f}")
