import numpy as np
np.set_printoptions(linewidth=200, precision=2, suppress=True)
w = dict(np.load("base.npz"))
W7=w["7.weight"]; b7=w["7.bias"]; W9=w["9.weight"]
d = W9[1]-W9[0]
for h in [376,375,205,448,416,398,362,196,5,485,374,442,483,290,489,122,277,342,172,170,244,13,67]:
    m = W7[h].reshape(64,7,7)
    print("unit", h, "diff %.2f"%d[h], "bias %.3f"%b7[h])
    print("abs-sum spatial map:")
    print(np.abs(m).sum(0))
    print("signed-sum spatial map:")
    print(m.sum(0))
