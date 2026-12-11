"""python work/montx.py CALL EP XLO XHI -> montage of decisions with x in window"""
import sys, numpy as np
sys.path.insert(0, "work")
from lib import load_call, montage
call, e, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
t = load_call(call)
idx = np.where((t["episode"] == e) & (t["x_before"] >= lo) & (t["x_before"] <= hi))[0]
labels = []
for i in idx:
    q = t["q"][i]
    labels.append(f"s{t['step'][i]} x{t['x_before'][i]} d{q[1]-q[0]:+.2f} {'J' if t['action'][i] else '.'}{'*' if t['random'][i] else ''}")
out = f"work/mx_{call}_{e}.png"
montage(t["picture"][idx], labels, out, ncol=6, scale=3)
print(out, len(idx))
