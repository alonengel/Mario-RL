"""Values of candidate 'Mario on the ground' / 'in the air' conv features at the critical edge decisions,
and their distributions in the pit approach zone (ahead 0..48) for ground vs air states."""
from pathlib import Path

import numpy as np

from common import feats

HERE = Path(__file__).resolve().parent
D = np.load(HERE / "data.npz")
Fs = {c: feats(c)[0] for c in (0, 1, 2)}
F = np.stack([Fs[c][i] for c, i in zip(D["call"], D["tidx"])])
x, feet = D["x"], D["feet"]
ahead = np.where(x < 1140, 1104 - x, 1376 - x)
FE = [1214, 136, 1213, 3131, 2782, 2788, 1900, 430, 2292, 1999, 2377, 319]
CRIT = [("want", 1, 18, 175), ("want", 2, 8, 139), ("want", 2, 8, 140), ("want", 1, 10, 200), ("want", 1, 22, 204),
        ("ok", 1, 22, 202), ("NOT", 0, 17, 344), ("NOT", 1, 10, 199), ("dies", 2, 11, 401), ("ok", 0, 17, 345)]
print("feature:      " + " ".join(f"{f:6d}" for f in FE))
for tag, c, e, s in CRIT:
    k = np.flatnonzero((D["call"] == c) & (D["ep"] == e) & (D["step"] == s))[0]
    print(f"{tag:4s} c{c}e{e:02d}s{s}: " + " ".join(f"{F[k, f]:6.2f}" for f in FE) + f"   feet {feet[k]:.0f}")
zone = (ahead > 0) & (ahead <= 48)
G = zone & (feet >= 71) & (feet <= 73)
A = zone & (feet <= 68)
for nm, m in (("G", G), ("A", A)):
    print(f"zone {nm} n={m.sum():3d} p10: " + " ".join(f"{np.percentile(F[m, f], 10):6.2f}" for f in FE))
    print(f"zone {nm} n={m.sum():3d} p50: " + " ".join(f"{np.percentile(F[m, f], 50):6.2f}" for f in FE))
    print(f"zone {nm} n={m.sum():3d} p90: " + " ".join(f"{np.percentile(F[m, f], 90):6.2f}" for f in FE))
