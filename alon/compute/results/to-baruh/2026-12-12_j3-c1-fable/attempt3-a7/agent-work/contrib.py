import sys, json
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = int(sys.argv[1]); x0=int(sys.argv[2]); x1=int(sys.argv[3]); bin_=int(sys.argv[4])
eps = [int(a) for a in sys.argv[5:]]
t = np.load(f"log/calls/{call:03d}/trace.npz")
w = dict(np.load(f"log/calls/{call:03d}/weights.npz"))
dW = (w["9.weight"][1]-w["9.weight"][0]).astype(np.float64)
db = float(w["9.bias"][1]-w["9.bias"][0])
ep, xb, q, hid = t["episode"], t["x_before"], t["q"], t["hidden"].astype(np.float64)
m = (xb>=x0)&(xb<x1)
if eps: m &= np.isin(ep, eps)
C = hid[m]*dW
print("bias diff", db, "frames", m.sum())
tot = np.abs(C).mean(0)
top = np.argsort(-tot)[:28]
bins = np.arange(x0, x1, bin_)
print("unit   diff  " + " ".join(f"{b:6d}" for b in bins))
xs = xb[m]
for h in top:
    row = []
    for b in bins:
        mm = (xs>=b)&(xs<b+bin_)
        row.append(C[mm,h].mean() if mm.any() else np.nan)
    print(f"{h:4d} {dW[h]:+6.2f}  " + " ".join(f"{v:+6.2f}" for v in row))
row=[]; 
for b in bins:
    mm=(xs>=b)&(xs<b+bin_)
    row.append((q[m][mm,1]-q[m][mm,0]).mean() if mm.any() else np.nan)
print("mean d      " + " ".join(f"{v:+6.2f}" for v in row))
rest = C.sum(1) - C[:,top].sum(1)
row=[]
for b in bins:
    mm=(xs>=b)&(xs<b+bin_)
    row.append(rest[mm].mean() if mm.any() else np.nan)
print("rest        " + " ".join(f"{v:+6.2f}" for v in row))
