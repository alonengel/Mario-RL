import numpy as np
w = dict(np.load("base.npz"))
for k, v in w.items():
    print(k, v.shape, v.dtype, "mean|.|=%.4f" % np.abs(v).mean())
W9, b9 = w["9.weight"], w["9.bias"]
print("9.bias", b9, "diff b1-b0 =", b9[1] - b9[0])
d = W9[1] - W9[0]
print("W9 diff stats: mean %.4f std %.4f min %.4f max %.4f" % (d.mean(), d.std(), d.min(), d.max()))
print("W9[0] stats: mean %.4f std %.4f | W9[1]: mean %.4f std %.4f" % (W9[0].mean(), W9[0].std(), W9[1].mean(), W9[1].std()))
print("corr(W9[0], W9[1]) = %.3f" % np.corrcoef(W9[0], W9[1])[0, 1])
order = np.argsort(d)
print("most negative diff (favor action 0 = no jump):", [(int(h), round(float(d[h]), 3)) for h in order[:15]])
print("most positive diff (favor jump):", [(int(h), round(float(d[h]), 3)) for h in order[::-1][:15]])
W7, b7 = w["7.weight"], w["7.bias"]
print("7.bias stats: mean %.4f std %.4f min %.4f max %.4f" % (b7.mean(), b7.std(), b7.min(), b7.max()))
rn = np.linalg.norm(W7, axis=1)
print("W7 row norms: mean %.3f min %.3f max %.3f" % (rn.mean(), rn.min(), rn.max()))
# per-channel weight energy in W7 (which conv channels matter)
W7r = W7.reshape(512, 64, 7, 7)
ch_energy = (W7r ** 2).sum(axis=(0, 2, 3))
print("channel energy (top 10):", [(int(c), round(float(ch_energy[c]), 2)) for c in np.argsort(ch_energy)[::-1][:10]])
print("channel energy (bottom 10):", [(int(c), round(float(ch_energy[c]), 4)) for c in np.argsort(ch_energy)[:10]])
