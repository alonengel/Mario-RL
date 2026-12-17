"""Mean activation of the atlas units in a few labelled situations + decomposition of their contribution to the key
action differences (statistics of the recorded forward pass; no edits evaluated)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import numpy as np  # noqa: E402

from common import ROOT, load_trace, load_weights, stack_index  # noqa: E402

UNITS = [446, 463, 322, 379, 93, 313, 480, 179, 427, 166, 132, 305, 230, 339, 20, 37, 189, 153, 228, 397, 421, 139]
t, res = load_trace(0)
W9 = load_weights(ROOT / "base.npz")["9.weight"]
ep, x, q, act = t["episode"], t["x_before"].astype(int), t["q"], t["action"]
H = t["hidden"].astype(np.float32)
N = len(ep)
qmax = q.max(1)
low, high = qmax <= 5, qmax > 50
_, valid, pos = stack_index(t)
stuck = np.zeros(N, bool)
for r in res["episodes"]:
    if r["end"] == "time_limit":
        rr = np.flatnonzero(ep == r["episode"])
        f0 = np.flatnonzero(x[rr] >= r["max_x"] - 10)[0]
        stuck[rr[f0:]] = True
i3 = np.flatnonzero(pos >= 3)
v3 = np.full(N, np.nan)
v3[i3] = (x[i3] - x[i3 - 3]) / 3.0
hasA = np.isin(act, [2, 4, 5, 7, 9])
onset = np.zeros(N, bool)
onset[1:] = hasA[1:] & ~hasA[:-1] & (ep[1:] == ep[:-1])
age = np.full(N, 99)
last = -10 ** 6
for i in range(N):
    if pos[i] == 0:
        last = -10 ** 6
    if i - last < 99:
        age[i] = i - last
    if onset[i]:
        last = i
BLOCK = np.array([434, 594, 722, 898])
dpipe = np.full(N, 9999)
for b in BLOCK[::-1]:
    m = x <= b + 2
    dpipe[m] = b - x[m]
died_goomba = [r["episode"] for r in res["episodes"] if r["end"] == "died" and r["max_x"] <= 320]
S = {
    "START x<76": ~stuck & (x < 76),
    "RUN open": high & (age >= 10) & (dpipe >= 120),
    "JUMP age<=5": high & (age <= 5),
    "GOOMBA x230-320": ~stuck & (x >= 230) & (x <= 320),
    "GOOMBA died-eps": np.isin(ep, died_goomba) & (x >= 230) & (x <= 320),
    "PIPE BASE": ~stuck & (dpipe >= -5) & (dpipe <= 4) & (np.nan_to_num(v3) < 2),
    "LOOP x611": stuck & (x < 700),
    "LOOP x812": stuck & (x >= 700),
}
out = {"n": {k: int(m.sum()) for k, m in S.items()}, "mean": {}, "contrib": {}}
lines = ["situation sizes: " + ", ".join(f"{k}={v}" for k, v in out["n"].items())]
lines.append("unit " + "".join(f"{k:>17s}" for k in S))
for u in UNITS:
    vals = [float(H[m, u].mean()) for m in S.values()]
    out["mean"][str(u)] = vals
    lines.append(f"{u:4d} " + "".join(f"{v:17.2f}" for v in vals))
# contributions to key action differences: mean over rows of h_u * (W9[a,u] - W9[b,u])
pairs = {"RAB-RB|HIGH": (4, 3, high), "RA-R|HIGH": (2, 1, high), "LAB-RAB|LOW": (9, 4, low), "A-noop|LOW": (5, 0, low)}
lines.append("\nmean contribution of the unit to Q[a]-Q[b] over the given rows")
lines.append("unit " + "".join(f"{k:>14s}" for k in pairs))
for u in UNITS:
    vals = [float((H[m, u] * (W9[a, u] - W9[b, u])).mean()) for a, b, m in pairs.values()]
    out["contrib"][str(u)] = vals
    lines.append(f"{u:4d} " + "".join(f"{v:14.3f}" for v in vals))
# context: totals over all 512 units for the same differences
tot = [float((H[m] @ (W9[a] - W9[b])).mean()) for a, b, m in pairs.values()]
lines.append("ALL  " + "".join(f"{v:14.3f}" for v in tot) + "   (all 512 units, without 9.bias)")
out["contrib_all"] = tot
out["pairs"] = list(pairs)
out["situations"] = list(S)
(HERE / "situations.json").write_text(json.dumps(out, indent=1))
(HERE / "situations.txt").write_text("\n".join(lines))
print("\n".join(lines))
