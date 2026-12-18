import numpy as np, sys
t = np.load("log/calls/000/trace.npz")
ep = t["episode"]; st = t["step"]; pic = t["picture"]
np.set_printoptions(linewidth=250)
m = np.flatnonzero((ep == 3) & (st >= 300) & (st < 372))
P = pic[m].astype(int)
# which pixels vary over this static stretch?
sd = P.std(axis=0)
rr, cc = np.nonzero(sd > 1.0)
print("varying pixels rows", sorted(set(rr.tolist())), "cols", sorted(set(cc.tolist())))
print("top-left HUD crop rows 4-14, cols 22-40 at step 300:")
print(P[0, 4:14, 22:40])
# time series for the most variable pixels
order = np.argsort(-sd.ravel())[:12]
for o in order:
    r, c = divmod(int(o), 84)
    print(f"pix ({r},{c}) sd {sd[r,c]:.1f}:", " ".join(str(v) for v in P[:, r, c]))
print("actions:", " ".join(str(v) for v in t["action"][m]))
