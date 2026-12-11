import numpy as np
w = dict(np.load("base.npz")); t = dict(np.load("log/calls/000/trace.npz"))
H = t["hidden"].astype(np.float32); d = w["9.weight"][1] - w["9.weight"][0]
x = t["x_before"]
units = [205, 398, 5, 485, 290, 489, 122, 172, 67, 214, 376, 375, 448, 416, 362, 196, 374, 442, 483, 277, 342, 170, 244, 13]
edges = np.arange(0, 2101, 100)
print("unit   d     " + " ".join(f"{e:>5d}" for e in edges[:-1]))
for h in units:
    row = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x < hi)
        row.append(f"{(H[m, h] * d[h]).mean():+5.2f}" if m.any() else "   . ")
    print(f"{h:4d} {d[h]:+5.2f} " + " ".join(row))
m = np.ones(len(x), bool)
print("n per bin  " + " ".join(f"{((x>=lo)&(x<hi)).sum():5d}" for lo, hi in zip(edges[:-1], edges[1:])))
