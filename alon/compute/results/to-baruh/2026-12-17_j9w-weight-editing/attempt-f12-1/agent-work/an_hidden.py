import numpy as np, json, sys
np.set_printoptions(precision=2, suppress=True, linewidth=250)
t = np.load("log/calls/000/trace.npz")
w = dict(np.load("base.npz"))
W9, b9 = w["9.weight"], w["9.bias"]
ep, st, x, q, a, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
h = t["hidden"].astype(np.float32)
N = len(ep)
# next x within episode
xn = np.r_[x[1:], x[-1]]; same = np.r_[ep[1:]==ep[:-1], False]
dx = np.where(same, xn-x, 0)
qm = q.mean(1)
print("Q mean pct", np.percentile(qm,[0,5,25,50,75,95,100]))
live = np.flatnonzero(np.linalg.norm(w["7.weight"],axis=1)>1)
print("live units", len(live))
print("frac active overall of dead units (mean act)", h[:, np.setdiff1d(np.arange(512),live)].mean(), "live", h[:,live].mean())
# contribution of dead units to Q differences
dead = np.setdiff1d(np.arange(512),live)
cd = h[:,dead] @ W9[:,dead].T
print("dead contribution to Q: mean", cd.mean(0), "std", cd.std(0))
cdc = cd - cd.mean(1,keepdims=True)
print("dead contribution centered std", cdc.std(0))
stuck = (qm < 5) & (qm > -5)
moving = qm > 40
print("stuck states", stuck.sum(), "moving", moving.sum())
print("unit  meanAct(stuck) meanAct(moving)  fracActive(stuck) fracActive(moving)  W9 mean  W9[4]-mean W9[2]-mean W9[9]-mean W9[5]-mean")
for u in live:
    print("%3d  %7.2f %7.2f   %5.2f %5.2f   %6.2f  %6.2f %6.2f %6.2f %6.2f" % (u, h[stuck,u].mean(), h[moving,u].mean(), (h[stuck,u]>0).mean(), (h[moving,u]>0).mean(), W9[:,u].mean(), W9[4,u]-W9[:,u].mean(), W9[2,u]-W9[:,u].mean(), W9[9,u]-W9[:,u].mean(), W9[5,u]-W9[:,u].mean()))
