"""Screen geometry (camera, pit edge column p, Mario column) of the critical edge decisions."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = np.load(HERE / "data.npz")
CRIT = [("want", 1, 18, 175), ("want", 2, 8, 139), ("want", 2, 8, 140), ("want", 1, 10, 200), ("want", 1, 22, 204),
        ("ok", 1, 22, 202), ("ok", 1, 22, 201), ("NOT", 0, 17, 344), ("NOT", 1, 10, 199), ("dies", 2, 11, 401),
        ("ok", 0, 17, 345), ("ok", 0, 2, 344), ("ok", 2, 11, 368), ("ok", 2, 11, 402)]
for tag, c, e, s in CRIT:
    k = np.flatnonzero((D["call"] == c) & (D["ep"] == e) & (D["step"] == s))[0]
    x = D["x"][k]
    edge = 1104 if x < 1140 else 1376
    p = D["p1"][k] if x < 1140 else D["p2"][k]
    print(f"{tag:5s} c{c}e{e:02d}s{s}: x {x} ahead {edge - x:4d} cam {D['cam'][k]:7.1f} (src {D['camsrc'][k]}) p {p:5.1f} "
          f"mcol {D['mcol'][k]:5.1f} p-mcol {p - D['mcol'][k]:5.1f} feet {D['feet'][k]:.0f}")
