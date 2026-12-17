"""Statistics only: how specific is each live unit's pre-activation to the early stretch (x 90-236) where the useless
hops start, compared with the G1 take-off / climb (x 236-330) and the rest of the level (x >= 330 and x < 60)?
Both calls' recorded observations, step-1 network (try1). Prints, per unit:
  mean/min pre at policy hop starts (x 100-236, on ground, A released, greedy A), quantiles on early ground rows,
  max pre in G1 rows (236-330), max pre in REST rows (>= 330), max pre at x < 90.
Usage: python work/analysis/g1/g03_zone_units.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call  # noqa: E402

np.set_printoptions(precision=2, suppress=True, linewidth=200)
HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
P, X, G, AIR, CJ, GA, RND, CALL, EP, QM = [], [], [], [], [], [], [], [], [], []
for call in (0, 1):
    res, tr = load_call(call)
    z = dict(np.load(HERE.parent / "state" / f"state_{call:03d}.npz"))
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    r = c["rows"]
    P.append(c["pre"])
    X.append(tr["x_before"][r])
    G.append(z["on_ground"][r].astype(bool))
    AIR.append(z["airborne"][r].astype(bool))
    CJ.append((z["a_held_prev"][r] == 0))
    GA.append(HA[c["Q1"].argmax(1)])
    RND.append(tr["random"][r].astype(bool))
    CALL.append(np.full(len(r), call))
    EP.append(tr["episode"][r])
    QM.append(c["Q1"].max(1))
P = np.concatenate(P); X = np.concatenate(X); G = np.concatenate(G); AIR = np.concatenate(AIR)
CJ = np.concatenate(CJ); GA = np.concatenate(GA); CALL = np.concatenate(CALL); QM = np.concatenate(QM)
# call-1 rows before the first divergence duplicate call-0 rows; keep them anyway (they are real states)
early_g = (X >= 100) & (X < 236) & G
early_a = (X >= 100) & (X < 236) & AIR
hop = early_g & CJ & GA
g1 = (X >= 236) & (X < 330)
rest = X >= 330
start = X < 90
live = np.flatnonzero((P > 0).any(0))
print(f"rows {len(X)}; hop starts {hop.sum()}, early ground {early_g.sum()}, early air {early_a.sum()}, G1 {g1.sum()}, rest {rest.sum()}, start {start.sum()}")
print("units with any positive pre on these rows:", len(live))
out = []
for u in live:
    p = P[:, u]
    out.append((u, p[hop].mean(), p[hop].min(), np.quantile(p[early_g], 0.1), np.median(p[early_g]), np.median(p[early_a]),
                p[g1].max(), np.quantile(p[g1], 0.99), p[rest].max(), np.quantile(p[rest], 0.999), p[start].max()))
out.sort(key=lambda t: -(t[2] - max(t[6], t[8])))
print(" unit | hop mean  hop min | early-gnd q10  med | early-air med | G1 max  q99 | REST max  q999 | start max | hopmin - max(G1max,RESTmax)")
for t in out[:40]:
    print(f" {t[0]:4d} | {t[1]:7.2f} {t[2]:7.2f} | {t[3]:7.2f} {t[4]:7.2f} | {t[5]:7.2f} | {t[6]:7.2f} {t[7]:6.2f} | {t[8]:7.2f} {t[9]:6.2f} | {t[10]:7.2f} | {t[2]-max(t[6], t[8]):+.2f}")
