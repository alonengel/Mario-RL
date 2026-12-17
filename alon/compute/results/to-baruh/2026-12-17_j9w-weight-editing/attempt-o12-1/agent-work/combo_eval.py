import numpy as np

G = np.load("work/G_feats.npy")
A = np.load("work/A_feats.npy")
combos = [
    ("f136", [(136, 1)]),
    ("f136-f779", [(136, 1), (779, -1)]),
    ("f136-f779-f2641", [(136, 1), (779, -1), (2641, -1)]),
    ("f136+f2787-f779-f2641", [(136, 1), (2787, 1), (779, -1), (2641, -1)]),
    ("f136+f2787-f779-f2641-f2790", [(136, 1), (2787, 1), (779, -1), (2641, -1), (2790, -1)]),
]
for name, cw in combos:
    zg = sum(v * G[:, f] for f, v in cw)
    za = sum(v * A[:, f] for f, v in cw)
    a95, a99 = np.percentile(za, [95, 99])
    g5, g10 = np.percentile(zg, [5, 10])
    print(f"{name:32s} ground p5 {g5:6.2f} p10 {g10:6.2f} median {np.median(zg):6.2f} | air median {np.median(za):6.2f}"
          f" p95 {a95:6.2f} p99 {a99:6.2f} | frac ground > air p95: {(zg > a95).mean():.2f}")
