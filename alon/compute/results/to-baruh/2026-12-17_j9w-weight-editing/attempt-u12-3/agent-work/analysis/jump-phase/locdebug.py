"""Print per-frame locator evidence peaks: python locdebug.py EP FROM TO"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import NAMES, load_trace  # noqa: E402

OUT = Path(__file__).resolve().parent
t, _ = load_trace(0)
L = np.load(OUT / "loc.npz")
E = L["E"]
e, a, b = map(int, sys.argv[1:4])
rr = np.flatnonzero(t["episode"] == e)
for p in range(a, min(b, len(rr))):
    i = rr[p]
    Ei = E[i]
    # window sums of 6 rows
    cs = np.r_[0, np.cumsum(np.r_[Ei, np.zeros(4)])]
    W = np.array([cs[y + 1] - cs[y - 5] for y in range(17, 87)])
    o = np.argsort(-W)
    peaks = []
    for k in o:
        y = k + 17
        if all(abs(y - q) > 4 for q, _ in peaks):
            peaks.append((y, W[k]))
        if len(peaks) == 3:
            break
    nz = np.flatnonzero(Ei > 5)
    print(f"pos {p:4d} x {t['x_before'][i]:4d} {NAMES[t['action'][i]]:6s} m {L['m'][i]:4d} y_dp {L['y_dp'][i]:3d} "
          f"feet {L['y'][i]:4.0f} conf {L['conf'][i]:5.1f} | peaks " + " ".join(f"{y}:{w:.0f}" for y, w in peaks)
          + f" | rows E>5: {nz.tolist()[:30]}")
