import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
t = np.load("log/calls/000/trace.npz")
valid = np.load("work/feat_000.npz")["valid"]
pre = np.load("work/pre_000.npy")
units = [349, 463, 322, 367, 379, 432, 137, 335, 244]
P = {u: pre[:,i] for i,u in enumerate(units)}
x = t["x_before"]; q = t["q"]; ep = t["episode"]; st = t["step"]; a = t["action"]
h = t["hidden"].astype(np.float32)
Mreg = valid & (q.mean(1) > 20)
S = valid & (h[:,349] > 8)
prev_same = np.r_[False, (ep[1:]==ep[:-1]) & (x[1:]==x[:-1])]
next_same = np.r_[(ep[1:]==ep[:-1]) & (x[1:]==x[:-1]), False]
static = valid & prev_same & next_same & (h[:,349]>8) & (h[:,463] > 0.75*h[:,349])
print("M states", Mreg.sum(), " static-at-tall-pipe states", static.sum())
for c, th in [(0.92,0),(1.0,2),(1.1,4),(1.24,6),(1.35,8),(1.45,10)]:
    Re = np.maximum(c*P[349] - P[463] - th, 0)
    m = Mreg & (Re > 0)
    m_off = Mreg & (Re>0) & (P[349] <= 0)
    print("c=%.2f th=%d | fires in M: %4d (%.1f%%), of which 349 off: %3d (max Re %.1f) | fires in static: %.0f%% (mean when on %.2f) | x-bins of M fires w/ 349 off: %s" % (
        c, th, m.sum(), 100*m.mean()/Mreg.mean(), m_off.sum(), Re[m_off].max() if m_off.any() else 0, 100*(Re[static]>0).mean(), Re[static][Re[static]>0].mean(),
        dict(zip(*np.unique(x[m_off]//100*100, return_counts=True)))))
# pipe-1 base check: states at x 433-436 static
p1 = valid & prev_same & (np.abs(x-434)<=2)
print("pipe-1 base states:", p1.sum(), " pre349 pct", np.percentile(P[349][p1],[0,25,50,75,100]), " pre463 pct", np.percentile(P[463][p1],[0,25,50,75,100]))
print("pre463 at airborne arrival (349>12, 463 hidden<5):", np.percentile(P[463][valid & (h[:,349]>12) & (h[:,463]<5)], [0,10,50,90,100]))
