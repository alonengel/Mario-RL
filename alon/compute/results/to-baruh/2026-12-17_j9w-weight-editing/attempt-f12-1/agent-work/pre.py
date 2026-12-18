import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
t = np.load("log/calls/000/trace.npz")
z = np.load("work/feat_000.npz"); feats = z["feats"].astype(np.float32); valid = z["valid"]
w = dict(np.load("base.npz"))
units = [349, 463, 322, 367, 379, 432, 137, 335, 244]
pre = feats @ w["7.weight"][units].T + w["7.bias"][units]
np.save("work/pre_000.npy", pre)
x = t["x_before"]; q = t["q"]
P = {u: pre[:,i] for i,u in enumerate(units)}
m = valid & (P[463] > 1.0) & (P[349] < 0.3*P[463])
print("463 on, 349 off: n =", m.sum())
print("  pre349 percentiles in those:", np.percentile(P[349][m], [0,5,25,50,75,95,100]))
print("  pre463 percentiles in those:", np.percentile(P[463][m], [0,5,25,50,75,95,100]))
# for strong ones
m3 = m & (P[463] > 8)
print("  strong (pre463>8): n=", m3.sum())
for i in np.flatnonzero(m3)[:60]:
    print("    ep%2d s%4d x%5d pre463 %5.1f pre349 %6.1f pre322 %6.1f pre367 %6.1f pre379 %6.1f pre432 %6.1f pre137 %6.1f meanQ %6.1f" % (t["episode"][i], t["step"][i], x[i], P[463][i], P[349][i], P[322][i], P[367][i], P[379][i], P[432][i], P[137][i], q[i].mean()))
Mreg = valid & (q.mean(1) > 20)
print("M regime: pre349 pct", np.percentile(P[349][Mreg],[0,1,5,25,50,75,95,99,100]))
print("M regime: pre463 pct", np.percentile(P[463][Mreg],[0,1,5,25,50,75,95,99,100]))
