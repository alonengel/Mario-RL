import numpy as np
np.set_printoptions(linewidth=200, precision=3, suppress=True)
w = dict(np.load("base.npz"))
for k, v in w.items():
    print(k, v.shape, v.dtype, "mean abs %.4f" % np.abs(v).mean(), "min %.3f max %.3f" % (v.min(), v.max()))
print("8.bias", w["8.bias"])
W8 = w["8.weight"]
print("8.weight row norms", np.linalg.norm(W8, axis=1))
# correlation between action rows
c = np.corrcoef(W8)
print("corr of W8 rows:\n", c)
print("6.bias stats", np.percentile(w["6.bias"], [0, 5, 25, 50, 75, 95, 100]))
print("6.weight row norms pct", np.percentile(np.linalg.norm(w["6.weight"], axis=1), [0, 5, 25, 50, 75, 95, 100]))
