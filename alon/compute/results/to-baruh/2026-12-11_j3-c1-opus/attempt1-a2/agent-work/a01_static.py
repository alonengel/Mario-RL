import numpy as np
w = dict(np.load("base.npz"))
for k, v in w.items():
    print(k, v.shape, v.dtype, "mean|.|=%.4f" % np.abs(v).mean(), "min=%.3f max=%.3f" % (v.min(), v.max()))
W9, b9 = w["9.weight"], w["9.bias"]
print("9.bias", b9, "diff b1-b0 =", b9[1]-b9[0])
d = W9[1]-W9[0]
print("d = W9[1]-W9[0]: mean %.4f std %.4f min %.4f max %.4f" % (d.mean(), d.std(), d.min(), d.max()))
order = np.argsort(d)
print("most negative d (favor action 0 = no jump):", [(int(i), round(float(d[i]),3)) for i in order[:15]])
print("most positive d (favor action 1 = jump):", [(int(i), round(float(d[i]),3)) for i in order[::-1][:15]])
print("W9[0] stats: mean %.4f, W9[1] mean %.4f" % (W9[0].mean(), W9[1].mean()))
s = W9[0]+W9[1]
print("corr(W9[0],W9[1]) = %.3f" % np.corrcoef(W9[0], W9[1])[0,1])
b7 = w["7.bias"]
print("7.bias: mean %.3f, min %.3f max %.3f, #neg %d" % (b7.mean(), b7.min(), b7.max(), (b7<0).sum()))
W7 = w["7.weight"]
rn = np.linalg.norm(W7, axis=1)
print("row norms of W7: mean %.3f min %.3f max %.3f" % (rn.mean(), rn.min(), rn.max()))
# per-channel weight mass
W7r = W7.reshape(512, 64, 7, 7)
chmass = np.abs(W7r).sum(axis=(0,2,3))
print("per-channel abs mass (top 10):", [(int(i), round(float(chmass[i]),1)) for i in np.argsort(chmass)[::-1][:10]])
print("per-channel abs mass (bottom 10):", [(int(i), round(float(chmass[i]),1)) for i in np.argsort(chmass)[:10]])
print("4.bias:", np.round(w["4.bias"], 2))
