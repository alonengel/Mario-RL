"""One line per active unit for the report: activity, mode, airborne/ground and enemy ratios (playing rows), x regions
where the unit is most active (playing rows), spatial variance centre, and the two most favoured / disfavoured actions.
Usage: python work/analysis/units/u20_summary_table.py  (writes units_table.txt)"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, NAMES  # noqa: E402

res, tr = load_call(0)
w = base()
W9 = w["9.weight"]
W9c = W9 - W9.mean(0, keepdims=True)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
E = dict(np.load(HERE / "enemies_000.npz"))
D = np.load(HERE / "dictionary.npz")
P = np.load(HERE / "profiles.npz")
G = np.load(HERE / "unit_groups.npz")
units = list(D["units"])
H = tr["hidden"].astype(np.float32)
qmax = tr["q"].max(1)
play = qmax >= 5
xb = tr["x_before"]
ea = np.nan_to_num(E["e_ahead_dcol"], nan=99)
ed = np.nan_to_num(np.abs(E["e_dcol"]), nan=99)
edges = P["edges"]
rr, cc = np.divmod(np.arange(49), 7)
FAM = {}
for fam, us in (("B", [148, 446]), ("S", [349, 322, 367, 432, 379, 137, 463, 244, 335]),
                ("R", [79, 92, 102, 132, 162, 166, 170, 179, 234, 248, 267, 280, 305, 310, 313, 343, 389, 427, 471, 480]),
                ("Ra", [447, 429, 15, 20, 230, 227, 339, 411, 258]),
                ("E", [122, 26, 129, 93, 189, 153, 228, 273, 89, 399, 139, 159, 448, 70, 181]),
                ("M", [17, 298, 397, 510, 421, 370, 307, 37, 213, 382, 329, 486])):
    for u in us:
        FAM[u] = fam
lines = ["| unit | fam | act% | mean playing | mean stuck | air/ground (playing) | enemy<=15 / none<=25 (playing) | "
         "peak x bins (playing, > 2x unit mean) | var centre (row,col) | W9 centred: top + / top - |",
         "|---|---|---|---|---|---|---|---|---|---|"]
for k, u in enumerate(units):
    h = H[:, u]
    mp, ms = h[play].mean(), h[~play].mean()
    air = h[play & z["airborne"]].mean()
    gnd = h[play & z["on_ground"]].mean()
    en = h[play & (ea <= 15)].mean()
    no = h[play & (ed > 25)].mean()
    xp = P["xprof_play"][k]
    peaks = [f"{int(edges[j])}-{int(edges[j + 1])}" for j in range(len(xp)) if xp[j] > 2 * max(mp, 0.3)]
    vs = np.maximum(D["var_share"][k], 0)
    r_, c_ = ((vs * rr).sum() / vs.sum(), (vs * cc).sum() / vs.sum()) if vs.sum() > 0 else (np.nan, np.nan)
    col = W9c[:, u]
    pos = np.argsort(-col)[:2]
    neg = np.argsort(col)[:2]
    lines.append(f"| {u} | {FAM[u]} | {100 * (h > 0).mean():.1f} | {mp:.2f} | {ms:.2f} | {(air + 0.3) / (gnd + 0.3):.2f} | "
                 f"{(en + 0.3) / (no + 0.3):.2f} | {' '.join(peaks) if peaks else '-'} | ({r_:.1f},{c_:.1f}) | "
                 + " ".join(f"{NAMES[a]} {col[a]:+.2f}" for a in pos) + " / " + " ".join(f"{NAMES[a]} {col[a]:+.2f}" for a in neg) + " |")
order = {"B": 0, "S": 1, "Ra": 2, "R": 3, "E": 4, "M": 5}
lines = lines[:2] + sorted(lines[2:], key=lambda s: (order[s.split("|")[2].strip()], int(s.split("|")[1])))
(HERE / "units_table.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
