"""Where does a unit fire? python unitwhere.py CALLDIR[,CALLDIR] UNIT THRESH"""
import sys
from collections import Counter

import numpy as np

S = ["0", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "D", "U"]
h, th = int(sys.argv[2]), float(sys.argv[3])
X, A, V = [], [], []
for d in sys.argv[1].split(","):
    t = np.load(f"{d}/trace.npz")
    X.append(t["x_before"]); A.append(t["action"]); V.append(t["hidden"][:, h].astype(np.float32))
X, A, V = map(np.concatenate, (X, A, V))
m = V > th
print(f"h{h} > {th}: {m.sum()} of {len(V)} decisions")
print("by x (50px):", sorted(Counter(int(x) // 50 * 50 for x in X[m]).items()))
print("actions there:", Counter(S[a] for a in A[m]).most_common(8))
