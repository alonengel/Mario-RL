import sys, numpy as np
sys.path.insert(0, "work")
from lib import load_call
np.set_printoptions(linewidth=400)
t = load_call("000")
idx = np.where(t["episode"] == 7)[0]
for s in [150, 153, 157, 160, 165]:
    i = idx[t["step"][idx] == s][0]
    p = t["picture"][i]
    print("step", s, "x", t["x_before"][i])
    print(p[38:84, 28:56])
vals, cnt = np.unique(t["picture"][idx[100]], return_counts=True)
print(sorted(zip(cnt, vals))[-10:])
