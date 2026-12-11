"""python work/mont.py CALL EP NLAST [out]  -> montage of the last NLAST decisions of an episode"""
import sys, numpy as np
sys.path.insert(0, "work")
from lib import load_call, montage
call, e, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
skip = int(sys.argv[4]) if len(sys.argv) > 4 else 0
t = load_call(call)
idx = np.where(t["episode"] == e)[0]
idx = idx[-n:] if skip == 0 else idx[-n-skip:-skip]
labels = []
for i in idx:
    q = t["q"][i]
    labels.append(f"s{t['step'][i]} x{t['x_before'][i]} d{q[1]-q[0]:+.2f} {'J' if t['action'][i] else '.'}{'*' if t['random'][i] else ''}")
out = f"work/m_{call}_{e}.png"
montage(t["picture"][idx], labels, out, ncol=6, scale=3)
print(out)
