import numpy as np
w = dict(np.load("base.npz"))
for k,v in w.items():
    print(k, v.shape, v.dtype, float(np.abs(v).mean()), float(v.min()), float(v.max()))
W9 = w["9.weight"]; b9 = w["9.bias"]
d = W9[1]-W9[0]
print("9.bias", b9, "diff", b9[1]-b9[0])
print("d stats: mean", d.mean(), "std", d.std(), "min", d.min(), "max", d.max())
o = np.argsort(d)
print("most negative d:", [(int(i), round(float(d[i]),3)) for i in o[:15]])
print("most positive d:", [(int(i), round(float(d[i]),3)) for i in o[-15:]])
print("corr W9[0],W9[1]:", np.corrcoef(W9[0],W9[1])[0,1])
print("W9 row norms", np.linalg.norm(W9,axis=1))
b7 = w["7.bias"]
print("7.bias stats", b7.mean(), b7.std(), b7.min(), b7.max())
W7 = w["7.weight"]
print("W7 row norm stats", np.linalg.norm(W7,axis=1).mean(), np.linalg.norm(W7,axis=1).min(), np.linalg.norm(W7,axis=1).max())
