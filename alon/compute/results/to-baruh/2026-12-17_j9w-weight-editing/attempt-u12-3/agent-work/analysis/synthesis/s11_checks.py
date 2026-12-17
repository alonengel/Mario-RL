"""Misc checks: E1c change locations, edge-loop R gaps, base L margins, downstream max_x by milestone."""
import numpy as np
import evalx as E
from syn_common import NAMES, HAS_A

W9 = E.W9b
dw = np.zeros_like(W9)
for u in (349, 367):
    dw[4, u] = W9[:, u].mean() - W9[4, u]
A1 = E.new_q(dw).argmax(1)
ch = A1 != E.A0
print("E1c changed rows with x<420:", int((ch & (E.x < 420)).sum()), " min x of any change:", int(E.x[ch].min()))
dw2 = np.zeros_like(W9); dw2[4, 122] = -0.18
A2 = E.new_q(dw2).argmax(1)
print("E2 changed rows:", int((A2 != E.A0).sum()), " overlap with E1c-changed rows:", int(((A2 != E.A0) & ch).sum()))

# edge loop: best R-action gap (R, R+A, R+B, R+A+B) below max, policy rows
R = [1, 2, 3, 4]
for k in ("LOW edge x600-640", "LOW edge x800-830", "LOW base settled(G k>=3)"):
    s = E.CATS[k]
    q = E.Q0[s]
    g = q.max(1) - q[:, R].max(1)
    print(f"{k:26s} best-R gap median {np.median(g):.2f} p75 {np.percentile(g, 75):.2f}; R-action chosen {np.isin(E.A0[s], R).mean():.3f}; "
          f"median gap R+A {np.median(q.max(1)-q[:,2]):.2f} R+B {np.median(q.max(1)-q[:,3]):.2f} R+A+B {np.median(q.max(1)-q[:,4]):.2f}")
# base L-margin when an L action wins (pipes 3/4, LOW, at base)
s = E.low & (np.abs(E.dnext) <= 6) & np.isin(E.A0, [6, 7, 8, 9])
q = E.Q0[s]
srt = np.sort(q, 1)
print("base rows where L wins:", int(s.sum()), " margin over best non-L median %.2f max %.2f" % (
    np.median(q[:, [6, 7, 8, 9]].max(1) - q[:, [0, 1, 2, 3, 4, 5, 10, 11]].max(1)),
    np.max(q[:, [6, 7, 8, 9]].max(1) - q[:, [0, 1, 2, 3, 4, 5, 10, 11]].max(1))))
# downstream: mean final max_x of games that passed milestones
res = E.D["res"]["episodes"]
mx = np.array([r["max_x"] for r in res])
for name, thr in (("passed first Goomba (max_x>345)", 345), ("passed pipe 3 (max_x>730)", 730), ("passed pipe 4 (max_x>905)", 905)):
    s = mx > thr
    print(f"{name}: n={s.sum()} mean max_x {mx[s].mean():.0f}")
print("score", mx.mean(), "first-Goomba deaths", np.sum(mx < 345), "timeouts", sum(r['end'] == 'time_limit' for r in res))
