"""Decision sensitivity (call 0, offline): distributions of the Q gap between the greedy action and each
alternative, by situation type; fraction of decisions an action would win if its Q were raised by DELTA
(e.g. a 9.bias change); the A-vs-no-A margin (a_pref) by situation.

Usage: python work/analysis/units/u05_sensitivity.py
Writes work/analysis/units/sensitivity.txt
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, NAMES  # noqa: E402

res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
E = dict(np.load(HERE / "enemies_000.npz"))
Q = tr["q"].astype(np.float64)
n = len(Q)
qmax = Q.max(1)
g = np.argmax(Q, 1)
gap = Q[np.arange(n), g][:, None] - Q            # >= 0; 0 for the greedy action itself
xb = tr["x_before"]
dxp = np.nan_to_num(z["dx_prev"], nan=0)
play = qmax >= 5
near_pipe = ((xb >= 400) & (xb < 436)) | ((xb >= 560) & (xb < 596)) | ((xb >= 680) & (xb < 724)) | ((xb >= 860) & (xb < 900))
enemy = np.nan_to_num(E["e_ahead_dcol"], nan=99) <= 15
T = {
    "ALL": np.ones(n, bool),
    "normal running (q>50, ground, moving right)": (qmax > 50) & z["on_ground"] & (dxp > 0),
    "playing, on ground (q>=5)": play & z["on_ground"],
    "playing, ascending": play & z["ascending"],
    "playing, descending/apex": play & z["airborne"] & ~z["ascending"],
    "playing, near pipe base or blocked": play & (near_pipe | z["blocked"]) & ~z["airborne"],
    "playing, enemy ahead <= 15 cols": play & enemy,
    "playing, can_jump (ground, A released)": play & z["can_jump"],
    "playing, ground & A held prev (landed)": play & z["on_ground"] & (z["a_held_prev"] == 1),
    "stuck (q<5) all": ~play,
    "stuck, pipe-2 top x600-640": ~play & (xb >= 600) & (xb < 640),
    "stuck, pipe-3 base x690-736": ~play & (xb >= 690) & (xb < 736),
    "stuck, pipe-4 base x860-912": ~play & (xb >= 860) & (xb < 912),
    "stuck, on ground & A held prev": ~play & z["on_ground"] & (z["a_held_prev"] == 1),
    "stuck, can_jump": ~play & z["can_jump"],
}
out = []
P = out.append
P("Gap = Q[greedy] - Q[a] (>= 0). Columns: percentiles 10/25/50/75/90 of the gap over decisions where a is NOT greedy;")
P("'win@D' = fraction of ALL decisions in the set where a would become greedy if Q[a] alone were raised by D")
P("(D = 0.03, 0.1, 0.3, 1, 3). 'greedy%' = how often a is the greedy action.\n")
deltas = [0.03, 0.1, 0.3, 1, 3]
for name, m in T.items():
    k = int(m.sum())
    if k == 0:
        continue
    P(f"### {name}: {k} decisions; max Q median {np.median(qmax[m]):.2f}; top1-top2 gap median "
      f"{np.median(np.sort(gap[m], 1)[:, 1]):.3f}, p10 {np.percentile(np.sort(gap[m], 1)[:, 1], 10):.3f}, "
      f"p90 {np.percentile(np.sort(gap[m], 1)[:, 1], 90):.3f}")
    gc = np.bincount(g[m], minlength=12) / k
    P(f"{'action':6s} {'greedy%':>7s} | {'p10':>6s} {'p25':>6s} {'p50':>6s} {'p75':>6s} {'p90':>6s} | " +
      " ".join(f"win@{d:<4}" for d in deltas))
    for a in range(12):
        ga = gap[m, a]
        ng = ga[g[m] != a]
        if len(ng):
            pc = np.percentile(ng, [10, 25, 50, 75, 90])
        else:
            pc = [np.nan] * 5
        wins = [((ga < d)).mean() for d in deltas]   # includes rows where a already greedy
        P(f"{NAMES[a]:6s} {100 * gc[a]:6.1f}% | " + " ".join(f"{v:6.2f}" for v in pc) + " | " +
          " ".join(f"{100 * v:7.1f}%" for v in wins))
    ap = z["a_pref"][m]
    P(f"a_pref (best A action - best non-A action): p10 {np.percentile(ap, 10):+.3f} p25 {np.percentile(ap, 25):+.3f} "
      f"median {np.median(ap):+.3f} p75 {np.percentile(ap, 75):+.3f} p90 {np.percentile(ap, 90):+.3f}; greedy holds A "
      f"{100 * (ap > 0).mean():.1f}%; |a_pref| < 0.1: {100 * (np.abs(ap) < 0.1).mean():.1f}%, < 0.3: "
      f"{100 * (np.abs(ap) < 0.3).mean():.1f}%, < 1: {100 * (np.abs(ap) < 1).mean():.1f}%\n")
(HERE / "sensitivity.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
