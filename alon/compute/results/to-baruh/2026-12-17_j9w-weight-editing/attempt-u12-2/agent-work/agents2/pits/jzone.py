"""All recorded decisions with the next pit edge 0..48 px ahead (unique approaches only), with phase and A state.
A state = whether the previous decision held A. Ground = tracker feet row 71-73."""
from pathlib import Path

import numpy as np

from common import HAS_A, SHORT, trace

HERE = Path(__file__).resolve().parent
APP = {1: [(0, 2), (0, 9), (0, 12), (0, 17), (0, 26), (1, 2), (1, 3), (1, 10), (1, 18), (1, 20), (1, 22), (1, 26), (1, 28),
           (2, 2), (2, 7), (2, 8), (2, 11), (2, 20), (2, 26)],
       2: [(0, 2), (0, 17), (1, 2), (1, 10), (1, 20), (1, 22), (1, 26), (1, 28), (2, 2), (2, 7), (2, 11), (2, 20), (2, 26)]}
DEATH = {1: {(0, 26), (1, 3), (1, 18), (2, 8)}, 2: {(0, 17), (1, 10), (1, 20), (1, 22), (2, 7), (2, 11), (2, 26)}}
T = {c: trace(c) for c in (0, 1, 2)}
TR = {c: np.load(HERE / f"track_{c}.npz") for c in (0, 1, 2)}
for pit, edge in ((1, 1104), (2, 1376)):
    print(f"######## pit {pit}")
    for (c, e) in APP[pit]:
        t, tr = T[c], TR[c]
        m = np.flatnonzero(t["episode"] == e)
        s = []
        for i in m:
            ahead = edge - t["x_before"][i]
            if not (0 < ahead <= 48):
                continue
            b = tr["bottom"][i]
            ph = "G" if 71 <= b <= 73 else ("P" if b >= 74 else ("air" if np.isfinite(b) else "?"))
            if ph == "air":
                ph = "up" if tr["bottom"][i] < tr["bottom"][i - 1] else ("dn" if tr["bottom"][i] > tr["bottom"][i - 1] else "ap")
            held = HAS_A[t["action"][i - 1]]
            q = t["q"][i]
            s.append(f"{ahead:3d}:{ph}{'/Aheld' if held else '/Afree'}:{SHORT[t['action'][i]]}{'*' if t['random'][i] else ''}"
                     f"({q[4] - q.max():+.1f})")
        tag = "DIED" if (c, e) in DEATH[pit] else "ok  "
        print(f" {tag} c{c}e{e:02d}: " + "  ".join(s))
