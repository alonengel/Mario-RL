import numpy as np
w = dict(np.load("base.npz"))
W7, b7, W9 = w["7.weight"], w["7.bias"], w["9.weight"]
d = W9[1] - W9[0]
W7r = W7.reshape(512, 64, 7, 7)
np.set_printoptions(precision=2, suppress=True, linewidth=150)
for h in [376, 375, 448, 416, 362, 196, 205, 398, 5, 485, 290, 489]:
    sp = (W7r[h] ** 2).sum(axis=0)  # 7x7 energy
    pos = W7r[h].clip(min=0).sum(axis=0)
    neg = (-W7r[h]).clip(min=0).sum(axis=0)
    print(f"unit {h} d={d[h]:+.3f} W9=({W9[0,h]:+.3f},{W9[1,h]:+.3f}) b7={b7[h]:+.3f} rownorm={np.linalg.norm(W7[h]):.2f}")
    print(" energy map (rows=top..bottom, cols=left..right), relative:")
    print((sp / sp.max()).round(2))
