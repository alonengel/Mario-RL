"""Controlled measurement of the conv-feature response to a goomba: call-0 frames with a frozen camera (Mario pinned
on top of pipe 2 at the left edge, x 609-614, about 7600 frames) where the goomba pair walks around. For goomba
position bins (left edge of the nearest box) compare the mean features with frames with no goomba in view."""
import numpy as np

from common import ROOT, trace

OUT = ROOT / "work" / "agents2" / "late-enemies"
t = trace(0)
L = np.load(OUT / "loc_0.npz")
x = t["x_before"]
m = t["exact"] & (x >= 609) & (x <= 614) & (L["mc"][:, 0] < 3)
cam = L["cam"][m]
print("frames", m.sum(), "camera values", np.unique(np.round(cam)).tolist()[:10])
idx = np.flatnonzero(m)
ng = L["ng"][idx]
g0 = L["g"][idx, 0, 0]
FE = t["feat"][idx]
none = ng == 0
print("no goomba frames", none.sum())
base = FE[none].mean(0)
for lo in range(40, 84, 6):
    sel = (ng >= 1) & (g0 >= lo) & (g0 < lo + 6)
    if sel.sum() < 5:
        continue
    d = FE[sel].mean(0) - base
    o = np.argsort(-np.abs(d))[:8]
    s = ", ".join(f"ch{f // 49}r{(f % 49) // 7}c{f % 7} {d[f]:+.2f}" for f in o)
    print(f"goomba left col {lo}-{lo + 5} (n={sel.sum()}): {s}")
