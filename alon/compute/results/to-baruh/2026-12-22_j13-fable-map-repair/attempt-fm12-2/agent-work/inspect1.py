import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
w = dict(np.load("base.npz"))
W6, b6, W8, b8 = w["6.weight"], w["6.bias"], w["8.weight"], w["8.bias"]
n6 = np.linalg.norm(W6, axis=1)
n8 = np.linalg.norm(W8, axis=0)
big = n6 > 3
print("hidden units with big W6 norm:", big.sum(), "small:", (~big).sum())
print("W8 col norm: big units mean %.3f, small units mean %.3f" % (n8[big].mean(), n8[~big].mean()))
print("b6: big units mean %.3f, small %.3f" % (b6[big].mean(), b6[~big].mean()))
print("small-unit W6 norms pct", np.percentile(n6[~big], [0, 25, 50, 75, 100]))
print("small-unit W8 col norms pct", np.percentile(n8[~big], [0, 25, 50, 75, 100]))
print("small-unit b6 pct", np.percentile(b6[~big], [0, 25, 50, 75, 100]))
# conv weights overview: how much each layer-1 filter looks at each class/frame
W1 = w["1.weight"]
e = np.abs(W1).sum(axis=(2, 3)).reshape(32, 4, 4)  # filter, frame, class
print("layer 1 energy per frame (mean over filters):", e.sum(axis=2).mean(axis=0))
print("layer 1 energy per class (mean over filters):", e.sum(axis=1).mean(axis=0))
