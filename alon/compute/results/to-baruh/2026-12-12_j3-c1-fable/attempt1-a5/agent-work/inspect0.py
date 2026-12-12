import numpy as np
w = dict(np.load("base.npz"))
for k, v in w.items():
    print(k, v.shape, v.dtype, float(np.abs(v).mean()), float(v.min()), float(v.max()))
W9 = w["9.weight"]; b9 = w["9.bias"]
print("9.bias", b9)
d = W9[1] - W9[0]
print("diff stats: mean", d.mean(), "abs mean", np.abs(d).mean(), "max", d.max(), "min", d.min())
order = np.argsort(d)
print("most negative (favor right):", [(int(i), round(float(d[i]), 3)) for i in order[:15]])
print("most positive (favor jump):", [(int(i), round(float(d[i]), 3)) for i in order[::-1][:15]])
print("W9 row0 mean", W9[0].mean(), "row1 mean", W9[1].mean())
print("corr rows", np.corrcoef(W9[0], W9[1])[0, 1])
b7 = w["7.bias"]
print("7.bias: mean", b7.mean(), "min", b7.min(), "max", b7.max())
W7 = w["7.weight"]
rn = np.linalg.norm(W7, axis=1)
print("W7 row norms: mean", rn.mean(), "min", rn.min(), "max", rn.max())
print("n rows with tiny norm", (rn < 0.5 * np.median(rn)).sum())
