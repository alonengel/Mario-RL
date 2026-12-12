import numpy as np, sys
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t = np.load("log/calls/000/trace.npz")
w = dict(np.load("base.npz"))
d = (w["9.weight"][1]-w["9.weight"][0]).astype(np.float64)
H = t["hidden"].astype(np.float64)
C = H*d  # contributions
ep = t["episode"]; x = t["x_before"]; q=t["q"]; a=t["action"]
dq = q[:,1]-q[:,0]
print("check recon err", np.abs(C.sum(1) + (w["9.bias"][1]-w["9.bias"][0]) - dq).max())
order = np.argsort(-np.abs(C).mean(0))
print("unit  d   mean_act  frac_on  mean|contrib|  mean_contrib")
for h in order[:45]:
    print(f"{h:4d} {d[h]:+.2f} {H[:,h].mean():7.2f} {(H[:,h]>0).mean():6.2f} {np.abs(C[:,h]).mean():7.3f} {C[:,h].mean():+7.3f}")
print("total mean contrib of rest:", C[:, order[45:]].sum(1).mean(), "std", C[:, order[45:]].sum(1).std())
np.save("work/order.npy", order)
