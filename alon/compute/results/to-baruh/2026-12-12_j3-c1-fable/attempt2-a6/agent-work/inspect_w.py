import numpy as np
w = dict(np.load("base.npz"))
for k,v in w.items():
    print(k, v.shape, v.dtype, float(np.abs(v).mean()), float(v.min()), float(v.max()))
W9 = w["9.weight"]; b9 = w["9.bias"]
print("b9", b9)
d = W9[1]-W9[0]
print("diff stats", d.mean(), d.std(), np.abs(d).max())
order = np.argsort(-np.abs(d))
print("top |diff| units:", [(int(i), round(float(d[i]),3)) for i in order[:30]])
print("W9 row0 mean/std", W9[0].mean(), W9[0].std(), "row1", W9[1].mean(), W9[1].std())
print("corr rows", np.corrcoef(W9[0],W9[1])[0,1])
b7 = w["7.bias"]
print("b7 stats", b7.mean(), b7.std(), b7.min(), b7.max())
W7 = w["7.weight"]
print("W7 row norms: ", np.linalg.norm(W7,axis=1)[:20])
