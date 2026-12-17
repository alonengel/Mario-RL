"""Find conv features that are high for a target camera range and low elsewhere (statistics only; the detector is then
hand-assembled from a few of them). python placefind.py CAM0 CAM1 [EXCL0 EXCL1]
Target = exact states whose located camera is in [CAM0, CAM1] and Mario not pinned at the left edge.
Elsewhere = all exact states with camera outside [EXCL0, EXCL1] (default CAM0-30 .. CAM1+30)."""
import sys

import numpy as np

from common import ROOT, trace

OUT = ROOT / "work" / "agents2" / "late-enemies"
c0, c1 = float(sys.argv[1]), float(sys.argv[2])
e0 = float(sys.argv[3]) if len(sys.argv) > 3 else c0 - 30
e1 = float(sys.argv[4]) if len(sys.argv) > 4 else c1 + 30
F, CAM, PIN, X = [], [], [], []
for call in (0, 1, 2):
    t = trace(call)
    L = np.load(OUT / f"loc_{call}.npz")
    ok = t["exact"]
    F.append(t["feat"][ok])
    CAM.append(L["cam"][ok])
    PIN.append(L["mc"][ok, 0] < 8)
    X.append(t["x_before"][ok])
F, CAM, PIN, X = map(np.concatenate, (F, CAM, PIN, X))
tg = (CAM >= c0) & (CAM <= c1) & ~PIN
el = (CAM < e0) | (CAM > e1)
print(f"target n={tg.sum()} (x range {X[tg].min()}-{X[tg].max()}), elsewhere n={el.sum()}")
lo = np.percentile(F[tg], 10, axis=0)
hi = np.percentile(F[el], 99.9, axis=0)
mx = F[el].max(0)
score = lo - hi
o = np.argsort(-score)[:15]
print("feature            tg_p10  tg_med   else_p99.9  else_max  score")
for f in o:
    print(f"f{f:4d} ch{f // 49:2d} r{(f % 49) // 7} c{f % 7}  {lo[f]:6.2f} {np.median(F[tg, f]):6.2f}   {hi[f]:6.2f}   {mx[f]:6.2f}  {score[f]:6.2f}")
