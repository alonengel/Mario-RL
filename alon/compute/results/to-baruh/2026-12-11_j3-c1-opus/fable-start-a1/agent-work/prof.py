"""python work/prof.py CALL XLO XHI BIN u1,u2,...  -> mean (min..max) contribution of units per x bin"""
import sys, numpy as np
sys.path.insert(0, "work")
from lib import load_call
call, lo, hi, bn = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
units = [int(u) for u in sys.argv[5].split(",")]
t = load_call(call); w = dict(np.load(f"log/calls/{call}/weights.npz"))
dW = w["9.weight"][1]-w["9.weight"][0]
H = t["hidden"].astype(np.float32); x = t["x_before"].astype(int); d = t["q"][:,1]-t["q"][:,0]
print("   x    n   d(mean,min,max)   " + " ".join(f"{u:>12d}" for u in units))
print("                  dW:        " + " ".join(f"{dW[u]:>+12.2f}" for u in units))
for b in range(lo, hi, bn):
    m = (x >= b) & (x < b+bn)
    if m.sum() == 0: continue
    s = " ".join(f"{(H[m][:,u]*dW[u]).mean():+5.1f}({(H[m][:,u]>0.05).mean():.1f})  " for u in units)
    print(f"{b:5d} {m.sum():3d} {d[m].mean():+5.1f} {d[m].min():+5.1f} {d[m].max():+5.1f}   {s}")
