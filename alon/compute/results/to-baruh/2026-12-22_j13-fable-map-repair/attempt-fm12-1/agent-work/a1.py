import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
w = dict(np.load("base.npz"))
W1 = w["1.weight"]  # (32,16,3,3)
# energy by frame and class
e = (W1**2).sum(axis=(2,3)).reshape(32,4,4)  # frame, class
print("conv1 energy per frame (sum over filters):", e.sum(axis=(0,2)))
print("conv1 energy per class (sum over filters):", e.sum(axis=(0,1)))
W6 = w["6.weight"]; b6 = w["6.bias"]
print("W6 row norms: min/mean/max", np.linalg.norm(W6,axis=1).min(), np.linalg.norm(W6,axis=1).mean(), np.linalg.norm(W6,axis=1).max())
print("b6 quantiles", np.quantile(b6,[0,.1,.5,.9,1]))
E = (W6.reshape(512,64,7,8)**2).sum(axis=(0,1))
print("W6 energy by spatial position (7x8):"); print(E)
