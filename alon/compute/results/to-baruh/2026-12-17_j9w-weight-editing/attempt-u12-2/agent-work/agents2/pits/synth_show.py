"""Show synthetic-pit response curves (feature change vs pit column p) for features with large responses."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
S = np.load(HERE / "synth_curves.npz")
P, base = S["P"], S["base"]
for name in ("pit1", "pit2"):
    d = S[name] - base  # (Np, 3136)
    print(f"===== {name}: features with max |change| > 0.8; curve = change at p = 20..84 step 2")
    big = np.flatnonzero(np.abs(d).max(0) > 0.8)
    for f in big:
        cur = d[(P >= 20) & (P % 2 == 0), f]
        s = "".join(f"{int(np.clip(np.round(v), -9, 9)):3d}" for v in cur)
        pk = P[np.argmax(d[:, f])]
        print(f"f{f:4d} c{f // 49:2d} r{(f % 49) // 7} c{f % 7} base {base[f]:4.1f} peak p {pk:4.0f} |{s}")
