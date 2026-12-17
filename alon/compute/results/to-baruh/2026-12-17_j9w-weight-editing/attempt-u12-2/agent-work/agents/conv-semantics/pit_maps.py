"""Feature maps (rows 4-6) for pit-approach frames vs. no-pit frames; also synthetic pit probe detail."""
import numpy as np
from common import load, ME
from probe_lib import make_bg, pit, feats, static

np.set_printoptions(precision=1, suppress=True, linewidth=220)
d = load()
F = d["feat"].astype(np.float32).reshape(-1, 64, 7, 7)
x, ep, st = d["x_before"], d["episode"], d["step"]
ACT = [2, 4, 6, 8, 15, 24, 25, 26, 38, 40, 46, 48, 51, 53, 54, 56, 63]
L = np.load(ME / "labels.npz")
pa = L["pit_ahead"]
print("pit-ahead states (ep, step, x):", [(int(ep[i]), int(st[i]), int(x[i])) for i in np.flatnonzero(pa)][:60])
# compare: pit-ahead vs running states 900<x<1040 or 1140<x<1300 (ground intact ahead) that are scrolling
camv = d["cam"] - d["cam"][d["idx"][:, 0]]
ctrl = d["exact"] & (camv >= 12) & (((x > 940) & (x < 1030)) | ((x > 1150) & (x < 1290)) | ((x > 1440) & (x < 1700)))
print("control n", ctrl.sum())
A, B = F[pa].mean(0), F[ctrl].mean(0)
for c in ACT:
    print(f"ch{c:2d} rows4-6 pit:  " + " | ".join(" ".join(f"{v:4.1f}" for v in A[c, r]) for r in (4, 5, 6)))
    print(f"      rows4-6 ctrl: " + " | ".join(" ".join(f"{v:4.1f}" for v in B[c, r]) for r in (4, 5, 6)))
# synthetic: pit (10 cols wide) at picture col 44 vs background; full rows 5,6
bg = make_bg()
F0 = feats(static(bg)[None])[0]
for pc in (36, 44, 52):
    Fp = feats(static(pit(bg, pc))[None])[0]
    print(f"\nsynthetic pit at picture cols {pc}..{pc + 9}: diff rows 5 | 6")
    for c in ACT:
        dd = Fp[c] - F0[c]
        if np.abs(dd[5:]).max() > 0.4:
            print(f"  ch{c:2d}: " + " ".join(f"{v:+4.1f}" for v in dd[5]) + " | " + " ".join(f"{v:+4.1f}" for v in dd[6]))
