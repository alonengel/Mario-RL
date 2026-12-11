import numpy as np
w = dict(np.load("base.npz"))
W9 = w["9.weight"]; d = W9[1]-W9[0]
W7 = w["7.weight"]; b7=w["7.bias"]
rn = np.linalg.norm(W7,axis=1)
big = np.where(rn>2)[0]
print("n big units", len(big))
print("rn sorted:", np.round(np.sort(rn)[::-1][:160],1))
for h in big[np.argsort(-np.abs(d[big]))][:60]:
    print(h, "rn %.1f b7 %.3f W9 %.3f %.3f d %.3f"%(rn[h], b7[h], W9[0,h], W9[1,h], d[h]))
small = np.where(rn<=2)[0]
print("small units: |d| mean", np.abs(d[small]).mean(), "max", np.abs(d[small]).max(), "b7 mean", b7[small].mean(), "W9 abs mean", np.abs(W9[:,small]).mean())
print("big units b7 mean", b7[big].mean())
