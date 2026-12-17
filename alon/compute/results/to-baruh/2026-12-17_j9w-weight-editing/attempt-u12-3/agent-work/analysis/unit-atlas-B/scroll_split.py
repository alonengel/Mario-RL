"""Does a unit follow Mario's speed or the screen scroll? Split non-stuck rows by a scroll indicator computed from the
ground rows (74..83 of the 84x84 picture: below the walking surface, so they change only when the screen scrolls)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import numpy as np  # noqa: E402

from common import load_trace, stack_index  # noqa: E402

UNITS = [446, 463, 322, 379, 93, 313, 480, 179, 427, 166, 132, 305, 230, 339, 20, 37, 189, 153, 228, 397, 421, 139]
t, res = load_trace(0)
ep, x, q, pics = t["episode"], t["x_before"].astype(int), t["q"], t["picture"]
H = t["hidden"].astype(np.float32)
N = len(ep)
_, valid, pos = stack_index(t)
stuck = np.zeros(N, bool)
for r in res["episodes"]:
    if r["end"] == "time_limit":
        rr = np.flatnonzero(ep == r["episode"])
        f0 = np.flatnonzero(x[rr] >= r["max_x"] - 10)[0]
        stuck[rr[f0:]] = True
ok3 = pos >= 3
i3 = np.flatnonzero(ok3)
g3 = np.full(N, np.nan)
g3[i3] = np.abs(pics[i3, 74:84].astype(np.int16) - pics[i3 - 3, 74:84].astype(np.int16)).mean((1, 2))
v3 = np.full(N, np.nan)
v3[i3] = (x[i3] - x[i3 - 3]) / 3.0
scroll = g3 > 2.0
print("g3 percentiles (nonstuck)", np.nanpercentile(g3[ok3 & ~stuck], [10, 25, 50, 75, 90]).round(2))
print("fraction scrolling among nonstuck rows with v3>4:", float(scroll[ok3 & ~stuck & (v3 > 4)].mean()))
groups = {
    "scroll&v>4": ok3 & ~stuck & scroll & (v3 > 4),
    "static&v>4": ok3 & ~stuck & ~scroll & (v3 > 4),
    "static&|v|<.5": ok3 & ~stuck & ~scroll & (np.abs(v3) < 0.5),
    "static&v<-1": ok3 & ~stuck & ~scroll & (v3 < -1),
    "stuck": ok3 & stuck,
}
print("n:", {k: int(m.sum()) for k, m in groups.items()})
print("x range of static&v>4:", np.percentile(x[groups["static&v>4"]], [5, 50, 95]))
out = {}
print("unit  " + " ".join(f"{k:>14s}" for k in groups))
for u in UNITS:
    vals = [float(H[m, u].mean()) for m in groups.values()]
    out[u] = vals
    print(f"{u:4d}  " + " ".join(f"{v:14.2f}" for v in vals))
(HERE / "scroll_split.json").write_text(json.dumps({"groups": list(groups), "n": {k: int(m.sum()) for k, m in groups.items()},
                                                    "means": {str(k): v for k, v in out.items()}}, indent=1))
