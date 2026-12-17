"""goomba1: do conv features (3136 = 64 ch x 7 x 7) separate 'descending low' from 'rising low' and 'ground'?
Statistics only (for understanding). Uses x in [100, 430], Mario at scroll position (screen col 36-40).
Groups by locator: DESC_low = airborne 2..20 rows above ground and moved down since last decision;
RISE_low = airborne 2..20 rows, moved up; GROUND = feet >= 71 now and at previous decision."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, x = t["episode"], t["step"], t["x_before"]
F = np.load(ROOT / "work" / "cache" / "feat000.npz")
feat, exact = F["feat"], F["exact"]
L = np.load(OUT / "loc.npz")
bot, mcol = L["m_bot"], L["mcol"]
N = len(ep)
prev_ok = np.r_[False, ep[1:] == ep[:-1]]
pb = np.r_[-1, bot[:-1]]
vy = bot - pb
base = (x >= 100) & (x <= 430) & exact & prev_ok & (bot >= 0) & (pb >= 0) & (mcol >= 35) & (mcol <= 40)
h = 72 - bot
D = base & (h >= 2) & (h <= 20) & (vy > 0)
R = base & (h >= 2) & (h <= 20) & (vy < 0)
Gd = base & (bot >= 71) & (pb >= 71)
print("n DESC_low %d RISE_low %d GROUND %d" % (D.sum(), R.sum(), Gd.sum()))
fD = feat[D].astype(np.float32); fR = feat[R].astype(np.float32); fG = feat[Gd].astype(np.float32)
# a feature is a clean 'descending' detector if its min over DESC exceeds its max over RISE and GROUND (or nearly)
qD10 = np.percentile(fD, 10, axis=0)
qR90 = np.percentile(fR, 90, axis=0)
qG90 = np.percentile(fG, 90, axis=0)
mD, mR, mG = fD.mean(0), fR.mean(0), fG.mean(0)
score = qD10 - np.maximum(qR90, qG90)
order = np.argsort(-score)
print("feature (c,r,col) | DESC p10 mean | RISE p90 mean | GROUND p90 mean | score")
for k in order[:20]:
    c, r, cc = k // 49, (k % 49) // 7, k % 7
    print(f"{k:4d} ({c:2d},{r},{cc}) | {qD10[k]:6.2f} {mD[k]:6.2f} | {qR90[k]:6.2f} {mR[k]:6.2f} | {qG90[k]:6.2f} {mG[k]:6.2f} | {score[k]:+.2f}")
# also features separating DESC from RISE only (ignoring ground)
score2 = qD10 - qR90
o2 = np.argsort(-score2)
print("\nDESC vs RISE only:")
for k in o2[:10]:
    c, r, cc = k // 49, (k % 49) // 7, k % 7
    print(f"{k:4d} ({c:2d},{r},{cc}) | {qD10[k]:6.2f} {mD[k]:6.2f} | {qR90[k]:6.2f} {mR[k]:6.2f} | {qG90[k]:6.2f} {mG[k]:6.2f} | {score2[k]:+.2f}")
np.savez(OUT / "convsep.npz", D=D, R=R, G=Gd, score=score, score2=score2)
