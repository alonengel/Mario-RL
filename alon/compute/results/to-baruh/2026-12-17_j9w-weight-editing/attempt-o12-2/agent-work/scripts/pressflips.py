"""Where are jump presses (A after non-A) removed by an edit? python pressflips.py CALLDIR FEATS EDITED.npz"""
import sys
from collections import Counter

import numpy as np

S = ["0", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "D", "U"]
HAS_A = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
d, fp, wp = sys.argv[1:4]
t = np.load(f"{d}/trace.npz")
f = np.load(fp)
idx, X = f["idx"], f["feats"].astype(np.float32)
w = dict(np.load(wp))
q1 = np.maximum(X @ w["7.weight"].T + w["7.bias"], 0) @ w["9.weight"].T + w["9.bias"]
ep, act, xb, rnd = t["episode"][idx], t["action"][idx], t["x_before"][idx], t["random"][idx]
prev = t["action"][idx - 1]
same = t["episode"][idx - 1] == ep
press = same & HAS_A[act] & ~HAS_A[prev] & ~rnd
a1 = q1.argmax(1)
gone = press & ~HAS_A[a1]
print(f"greedy presses {press.sum()}, removed by edit {gone.sum()}")
print("removed presses by x:", sorted(Counter(int(x) // 100 * 100 for x in xb[gone]).items()))
print("all presses by x:   ", sorted(Counter(int(x) // 100 * 100 for x in xb[press]).items()))
