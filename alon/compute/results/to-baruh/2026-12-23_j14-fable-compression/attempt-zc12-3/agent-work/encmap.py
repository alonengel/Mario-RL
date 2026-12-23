import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
w = dict(np.load("base.npz"))
W = w["0.enc_7_weight"].reshape(32, 64, 7, 7) / w["0.code_std"][:, None, None, None]
E = np.sqrt((W ** 2).sum(1))          # (32, 7, 7) weight norm per spatial position
print("overall mean map (rows = top..bottom, cols = left..right)")
print(E.mean(0))
for d in range(32):
    m = E[d]
    r, c = np.unravel_index(m.argmax(), m.shape)
    print(d, "max at row %d col %d" % (r, c), "row profile", m.mean(1), "col profile", m.mean(0))
