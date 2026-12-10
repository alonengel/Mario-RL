"""Static statistics of the editable layers of base.npz (no game, no fitting)."""
import numpy as np

w = dict(np.load("base.npz"))
for k, v in w.items():
    print(f"{k:16s} {str(v.shape):20s} mean|.|={np.abs(v).mean():.4f} min={v.min():.3f} max={v.max():.3f}")

W9, b9 = w["9.weight"], w["9.bias"]
W7, b7 = w["7.weight"], w["7.bias"]
print("9.bias", b9, "diff", b9[1] - b9[0])
d = W9[1] - W9[0]
print("W9 diff (Q1-Q0 per hidden): mean %.4f  std %.4f  min %.3f max %.3f" % (d.mean(), d.std(), d.min(), d.max()))
print("W9 sum row0 %.3f row1 %.3f" % (W9[0].sum(), W9[1].sum()))
o = np.argsort(d)
print("most anti-jump units:", [(int(i), round(float(d[i]), 3)) for i in o[:15]])
print("most pro-jump units :", [(int(i), round(float(d[i]), 3)) for i in o[::-1][:15]])
print("corr(W9[0],W9[1]) = %.3f" % np.corrcoef(W9[0], W9[1])[0, 1])
print("7.bias: mean %.3f std %.3f min %.3f max %.3f" % (b7.mean(), b7.std(), b7.min(), b7.max()))
n7 = np.linalg.norm(W7, axis=1)
print("row norms of W7: mean %.3f min %.3f max %.3f" % (n7.mean(), n7.min(), n7.max()))
# how the 7.weight mass is spread over the 7x7 positions and the 64 channels
m = np.abs(W7).reshape(512, 64, 7, 7)
print("mean |W7| per position (row x col):")
print(np.round(m.mean(axis=(0, 1)), 4))
pc = m.mean(axis=(0, 2, 3))
print("mean |W7| per channel: min %.4f max %.4f" % (pc.min(), pc.max()))
