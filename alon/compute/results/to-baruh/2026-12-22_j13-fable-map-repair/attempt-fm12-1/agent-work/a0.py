import numpy as np
w = dict(np.load("base.npz"))
for k,v in w.items():
    print(k, v.shape, v.dtype, float(np.abs(v).mean()), float(v.min()), float(v.max()))
print("8.bias", np.round(w["8.bias"],3))
W8 = w["8.weight"]
print("row norms of W8", np.round(np.linalg.norm(W8,axis=1),3))
# correlation between action rows
c = np.corrcoef(W8)
np.set_printoptions(linewidth=200, precision=2, suppress=True)
print(c)
