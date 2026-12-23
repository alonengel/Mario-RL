import sys, numpy as np
sys.path.insert(0, "work")
from util import *
t = load_trace(0)
for k, v in t.items():
    print(k, v.shape, v.dtype)
ep = t["episode"]
print("decisions", len(ep))
code = t["hidden"][:, :32]
print("code mean", np.round(code.mean(0), 2))
print("code std ", np.round(code.std(0), 2))
# episode 20 went farthest: contact sheet of every 2nd picture
for e in (20, 0):
    m = np.flatnonzero(ep == e)
    pics = t["picture"][m]
    print("ep", e, "n", len(m), "x", t["x_before"][m][:60])
    print("actions", t["action"][m][:60], "random", t["random"][m][:60].astype(int))
    save_png(f"work/ep{e}_a.png", sheet(pics[:48], cols=8, scale=3))
