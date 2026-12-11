import sys, numpy as np
sys.path.insert(0, "work")
from lib import load_call
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t = load_call("000")
w = dict(np.load("base.npz"))
dW = w["9.weight"][1]-w["9.weight"][0]; db = w["9.bias"][1]-w["9.bias"][0]
H = t["hidden"].astype(np.float32)
C = H*dW
d = t["q"][:,1]-t["q"][:,0]
print("check recon err", np.abs(C.sum(1)+db-d).max())
print("N decisions", len(d), "frac d>0", (d>0).mean(), "mean d", d.mean(), "std d", d.std())
ma = np.abs(C).mean(0); sd = C.std(0); mu = C.mean(0)
o = np.argsort(-sd)[:40]
print("unit  dW   meanC  stdC  meanH  fracActive")
for h in o:
    print(f"{h:4d} {dW[h]:+.2f} {mu[h]:+.3f} {sd[h]:.3f} {H[:,h].mean():.3f} {(H[:,h]>0).mean():.2f}")
print("sum of std of top 20:", sd[o[:20]].sum(), "all:", sd.sum())
print("active units (frac>0.01):", ((H>0).mean(0)>0.01).sum(), "never active:", ((H>0).mean(0)==0).sum())
