import numpy as np
np.set_printoptions(linewidth=200, precision=2, suppress=True)
w = dict(np.load("base.npz"))
W9 = w["9.weight"]; d = W9[1]-W9[0]
W7 = w["7.weight"].reshape(512,64,7,7)
for h in [376,375,205,448,416,398,362,196,5,485]:
    E = np.sqrt((W7[h]**2).sum(0))
    net = W7[h].sum(0)
    print("unit", h, "d %.2f"%d[h], "b7 %.3f"%w["7.bias"][h])
    print("  L2 norm per position:"); print(E)
    ch = (W7[h]**2).sum((1,2)); o = np.argsort(-ch)[:8]
    print("  top channels:", [(int(c), round(float(ch[c]),1)) for c in o])
