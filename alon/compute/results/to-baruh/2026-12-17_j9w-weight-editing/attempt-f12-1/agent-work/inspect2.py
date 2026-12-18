import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
w = dict(np.load("base.npz"))
W7, b7, W9, b9 = w["7.weight"], w["7.bias"], w["9.weight"], w["9.bias"]
rn = np.linalg.norm(W7,axis=1)
print("num rows norm>1:", (rn>1).sum(), " >3:", (rn>3).sum())
cn = np.linalg.norm(W9,axis=0)
print("W9 col norms pct", np.percentile(cn,[0,5,25,50,75,95,100]))
print("corr rn, cn", np.corrcoef(rn,cn)[0,1])
order = np.argsort(-cn)
print("top units by W9 col norm")
for h in order[:40]:
    print(h, "W7norm %.2f b7 %.3f"%(rn[h], b7[h]), "W9col", W9[:,h])
# W9 col: how much variance across actions (the part that matters)
dev = W9 - W9.mean(0, keepdims=True)
dn = np.linalg.norm(dev,axis=0)
print("dev norms pct", np.percentile(dn,[0,5,25,50,75,95,100]))
print("mean col", np.percentile(W9.mean(0),[0,5,25,50,75,95,100]))
