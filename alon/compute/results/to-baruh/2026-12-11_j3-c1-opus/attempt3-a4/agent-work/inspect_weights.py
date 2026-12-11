import numpy as np
w = dict(np.load("<packet>/base.npz"))
for k, v in w.items():
    print(k, v.shape, v.dtype, "mean|.|=%.4f" % np.abs(v).mean(), "min=%.4f max=%.4f" % (v.min(), v.max()))
W9, b9 = w["9.weight"], w["9.bias"]
d = W9[1] - W9[0]
print("9.bias", b9, "bias diff Q1-Q0 =", b9[1] - b9[0])
print("W9 diff stats: mean %.4f std %.4f min %.4f max %.4f" % (d.mean(), d.std(), d.min(), d.max()))
print("W9 row0 mean %.4f row1 mean %.4f" % (W9[0].mean(), W9[1].mean()))
print("corr(W9[0],W9[1]) = %.4f" % np.corrcoef(W9[0], W9[1])[0, 1])
order = np.argsort(d)
print("most negative diff (favor action 0 = right):", [(int(i), round(float(d[i]), 3)) for i in order[:15]])
print("most positive diff (favor action 1 = jump):", [(int(i), round(float(d[i]), 3)) for i in order[::-1][:15]])
b7 = w["7.bias"]
print("7.bias: mean %.4f, #neg %d, #pos %d" % (b7.mean(), (b7 < 0).sum(), (b7 > 0).sum()))
W7 = w["7.weight"]
rown = np.linalg.norm(W7, axis=1)
print("W7 row norms: mean %.3f min %.3f max %.3f" % (rown.mean(), rown.min(), rown.max()))
# How many hidden units are "dead" by weight structure? unknown without data.
