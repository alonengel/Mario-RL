import sys, numpy as np
sys.path.insert(0, "work")
from lib import load_call
from PIL import Image
call, e = sys.argv[1], int(sys.argv[2]); steps = [int(s) for s in sys.argv[3:]]
t = load_call(call)
idx = np.where(t["episode"] == e)[0]
ims = [t["picture"][idx[t["step"][idx] == s][0]] for s in steps]
big = np.concatenate(ims, axis=1)
Image.fromarray(big).resize((big.shape[1]*5, big.shape[0]*5), Image.NEAREST).save("work/zoom.png")
