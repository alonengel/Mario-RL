import numpy as np
w = dict(np.load("base.npz"))
for k,v in w.items():
    print(k, v.shape, v.dtype, float(np.abs(v).mean()), float(v.min()), float(v.max()))
W9 = w["9.weight"]; b9 = w["9.bias"]
print("b9", b9)
d = W9[1]-W9[0]
print("diff stats", d.mean(), d.std(), np.abs(d).mean(), d.min(), d.max())
print("W9 sum", (W9[1]+W9[0]).mean())
order = np.argsort(-np.abs(d))
print("top diff units", [(int(i), round(float(d[i]),3)) for i in order[:30]])
print("7.bias stats", w["7.bias"].mean(), w["7.bias"].std(), w["7.bias"].min(), w["7.bias"].max())
print("7.weight row norms", np.linalg.norm(w["7.weight"],axis=1)[:20])
