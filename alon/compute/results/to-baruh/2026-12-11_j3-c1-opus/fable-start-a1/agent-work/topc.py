"""python work/topc.py CALL EP XLO XHI : per-decision top unit contributions to d"""
import sys, numpy as np
sys.path.insert(0, "work")
from lib import load_call
call, e, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
t = load_call(call)
w = dict(np.load(f"log/calls/{call}/weights.npz"))
dW = w["9.weight"][1]-w["9.weight"][0]; db = w["9.bias"][1]-w["9.bias"][0]
idx = np.where((t["episode"] == e) & (t["x_before"] >= lo) & (t["x_before"] <= hi))[0]
H = t["hidden"].astype(np.float32)
# "background" contribution: the always-on units
for i in idx:
    c = H[i]*dW
    o = np.argsort(-np.abs(c))[:10]
    q = t["q"][i]
    print(f"s{t['step'][i]:4d} x{t['x_before'][i]:5d} d{q[1]-q[0]:+6.2f} {'J' if t['action'][i] else '.'}{'*' if t['random'][i] else ' '} | " + " ".join(f"{h}:{c[h]:+.2f}" for h in o))
