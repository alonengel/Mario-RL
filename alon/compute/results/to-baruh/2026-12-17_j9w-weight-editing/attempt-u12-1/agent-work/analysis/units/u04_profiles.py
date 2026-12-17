"""Situation profiles of the 67 active units inside two strata (playing: max Q >= 5; stuck: max Q < 5),
x-position profiles, and activation correlations (for grouping units into families). Offline, call 0.

Usage: python work/analysis/units/u04_profiles.py
Writes work/analysis/units/profiles.txt and profiles.npz.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, NAMES  # noqa: E402

np.set_printoptions(precision=2, suppress=True, linewidth=220)
res, tr = load_call(0)
w = base()
W9 = w["9.weight"]
W9c = W9 - W9.mean(0, keepdims=True)
H = tr["hidden"].astype(np.float32)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
E = dict(np.load(HERE / "enemies_000.npz"))
G = np.load(HERE / "unit_groups.npz")
units = G["trained"]
Hu = H[:, units]
qmax = tr["q"].max(1)
xb = tr["x_before"]
dxp = np.nan_to_num(z["dx_prev"], nan=0)
dy = z["dy"]
play = qmax >= 5
stuck = ~play
out = []
P = out.append

# ---------- strata ----------
conds = {
    "ground": z["on_ground"], "asc": z["ascending"], "apex": z["airborne"] & (np.nan_to_num(dy, nan=9) == 0),
    "desc": z["descending"], "movR": dxp > 0, "blocked": z["blocked"], "still": (dxp == 0) & ~z["blocked"],
    "movL": dxp < 0, "edge": z["at_left_edge"], "enemy<=15": np.nan_to_num(E["e_ahead_dcol"], nan=99) <= 15,
    "noEnemy<=25": np.nan_to_num(np.abs(E["e_dcol"]), nan=99) > 25, "canjump": z["can_jump"],
    "landing": z["landing"], "Aheld&ground": z["on_ground"] & (z["a_held_prev"] == 1),
}
P("rows: playing (max Q >= 5) %d, stuck %d" % (play.sum(), stuck.sum()))
P("counts in playing: " + ", ".join(f"{k} {int((v & play).sum())}" for k, v in conds.items()))
P("counts in stuck:   " + ", ".join(f"{k} {int((v & stuck).sum())}" for k, v in conds.items()))
prof_play = np.array([[Hu[c & play, k].mean() if (c & play).any() else np.nan for c in conds.values()] for k in range(len(units))])
prof_stuck = np.array([[Hu[c & stuck, k].mean() if (c & stuck).any() else np.nan for c in conds.values()] for k in range(len(units))])

# ---------- x profiles ----------
edges = [0, 100, 200, 250, 300, 350, 400, 450, 500, 550, 600, 640, 680, 720, 760, 800, 850, 900, 1000, 1300, 4000]
xprof = np.zeros((len(units), len(edges) - 1))
xprof_play = np.zeros((len(units), len(edges) - 1))
for j in range(len(edges) - 1):
    m = (xb >= edges[j]) & (xb < edges[j + 1])
    xprof[:, j] = Hu[m].mean(0)
    mp = m & play
    xprof_play[:, j] = Hu[mp].mean(0) if mp.any() else np.nan
P("x bins: " + " ".join(f"{a}-{b}" for a, b in zip(edges[:-1], edges[1:])))
P("rows per x bin (playing): " + " ".join(str(int(((xb >= a) & (xb < b) & play).sum())) for a, b in zip(edges[:-1], edges[1:])))

# ---------- correlations ----------
Cm = np.corrcoef(Hu.T)
Cp = np.corrcoef(Hu[play].T)

order = np.argsort(-G["spread"][units])
names = list(conds)
for k in order:
    u = units[k]
    P(f"\n=== unit {u}  (active {100 * (Hu[:, k] > 0).mean():.1f}%, playing mean {Hu[play, k].mean():.2f}, stuck mean {Hu[stuck, k].mean():.2f})")
    P("  playing: " + " ".join(f"{nm} {prof_play[k, j]:.2f}" for j, nm in enumerate(names)))
    P("  stuck:   " + " ".join(f"{nm} {prof_stuck[k, j]:.2f}" for j, nm in enumerate(names)))
    P("  x profile (playing rows): " + " ".join(f"{v:.1f}" for v in xprof_play[k]))
    cc = Cp[k].copy()
    cc[k] = -9
    top = np.argsort(-cc)[:5]
    P("  most correlated (playing rows): " + ", ".join(f"{units[t]} {Cp[k, t]:.2f}" for t in top) +
      " | most anti: " + ", ".join(f"{units[t]} {Cp[k, t]:.2f}" for t in np.argsort(cc)[:3]))
    col = W9c[:, u]
    P("  W9 centred: " + " ".join(f"{NAMES[a]}{col[a]:+.2f}" for a in range(12)))
(HERE / "profiles.txt").write_text("\n".join(out), encoding="utf-8")
np.savez(HERE / "profiles.npz", units=units, prof_play=prof_play, prof_stuck=prof_stuck, conds=np.array(names),
         xprof=xprof, xprof_play=xprof_play, edges=np.array(edges), Cm=Cm, Cp=Cp)
print("\n".join(out[:4]))
print("wrote profiles.txt")
