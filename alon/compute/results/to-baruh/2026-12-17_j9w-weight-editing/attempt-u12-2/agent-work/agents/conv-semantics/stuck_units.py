"""Where are the 'stuck' units active? By camera position, Mario screen x, scroll, pipe distance."""
import numpy as np
from common import load, ME

np.set_printoptions(precision=2, suppress=True, linewidth=220)
d = load(feat=False)
H = d["hidden"].astype(np.float32)
x, ep, cam, sx, pd = d["x_before"], d["episode"], d["cam"], d["sx"], d["pipe_dist"]
q = d["q"]
L = np.load(ME / "labels.npz")
camv, ndiff = L["camv"], L["ndiff"]
U = [349, 322, 432, 367, 379, 137, 463, 244, 335, 129]
print("units:", U)


def show(name, m):
    if m.sum() == 0:
        return
    fr = [(H[m, h] > 0).mean() for h in U]
    mh = [H[m, h].mean() for h in U]
    print(f"{name:42s} n={m.sum():5d} Qmax={q[m].max(1).mean():6.1f} frac on: " + " ".join(f"{v:.2f}" for v in fr) +
          " | mean h349 %.1f h322 %.1f" % (mh[0], mh[1]))


show("all", np.ones(len(x), bool))
print("-- by x range (all states)")
for a, b in [(0, 200), (200, 400), (400, 560), (560, 640), (640, 700), (700, 730), (730, 800), (800, 860), (860, 920), (920, 1100), (1100, 3000)]:
    show(f"x in [{a},{b})", (x >= a) & (x < b))
print("-- approaching pipe 3 (x 640-722) split by scrolling")
show("x 640-722 & scrolling(camv>=12)", (x >= 640) & (x <= 722) & (camv >= 12))
show("x 640-722 & cam static(camv==0)", (x >= 640) & (x <= 722) & (camv == 0))
show("x 700-722 & sx>=90 (Mario near pipe3, normal pos)", (x >= 700) & (x <= 722) & (sx >= 90))
show("x 700-722 & sx>=90 & camv>0", (x >= 700) & (x <= 722) & (sx >= 90) & (camv > 0))
show("x 700-722 & sx>=90 & camv==0", (x >= 700) & (x <= 722) & (sx >= 90) & (camv == 0))
print("-- pipe 4 approach (x 860-898)")
show("x 860-898 & camv>=12", (x >= 860) & (x <= 898) & (camv >= 12))
show("x 860-898 & camv==0", (x >= 860) & (x <= 898) & (camv == 0))
print("-- pinned scenes")
show("cam~614 & sx<=6", (np.abs(cam - 614) < 3) & (sx <= 6))
show("cam~614 & sx>20", (np.abs(cam - 614) < 3) & (sx > 20))
show("cam~814 & sx<=6", (np.abs(cam - 814) < 3) & (sx <= 6))
print("-- pipe 1 / pipe 2 approaches")
show("x 400-434 (pipe1 ahead)", (x >= 400) & (x <= 434))
show("x 560-594 (pipe2 ahead)", (x >= 560) & (x <= 594))
