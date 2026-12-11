import sys, numpy as np
sys.path.insert(0, "work")
from lib import load_call
from PIL import Image
t = load_call("000")
idx = np.where(t["episode"] == 7)[0]
ims = []
for s in [150, 153, 157, 160, 165, 166]:
    i = idx[t["step"][idx] == s][0]
    ims.append(t["picture"][i])
big = np.concatenate(ims, axis=1)
Image.fromarray(big).resize((big.shape[1]*4, big.shape[0]*4), Image.NEAREST).save("work/zoom.png")
import numpy as np
np.set_printoptions(linewidth=400, threshold=100000)
i = idx[t["step"][idx] == 150][0]
print(t["picture"][i][60:80, 30:52])
i = idx[t["step"][idx] == 157][0]
print(t["picture"][i][36:56, 30:52])
