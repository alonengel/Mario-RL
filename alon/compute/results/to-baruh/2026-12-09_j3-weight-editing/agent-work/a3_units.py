"""Static look at the hidden units that carry most of Q1-Q0."""
import numpy as np

np.set_printoptions(linewidth=200, precision=2, suppress=True)
w = dict(np.load("base.npz"))
W9, b9, W7, b7 = w["9.weight"], w["9.bias"], w["7.weight"], w["7.bias"]
d = W9[1] - W9[0]
s = W9[1] + W9[0]
n7 = np.linalg.norm(W7, axis=1)
print("units with |d|>0.3:", int((np.abs(d) > 0.3).sum()), " |d|>0.1:", int((np.abs(d) > 0.1).sum()))
print("unit   d      W9[0]   W9[1]   b7     |W7row|  top positions (row,col: share of |W7|)")
for h in np.argsort(-np.abs(d))[:30]:
    m = np.abs(W7[h]).reshape(64, 7, 7).sum(0)
    m = m / m.sum()
    top = np.argsort(-m.ravel())[:4]
    print(f"{h:4d} {d[h]:6.2f} {W9[0, h]:7.2f} {W9[1, h]:7.2f} {b7[h]:6.2f} {n7[h]:7.2f}   " +
          "  ".join(f"({i // 7},{i % 7}:{m.ravel()[i]:.2f})" for i in top))
print("\nlargest-norm rows of W7:")
for h in np.argsort(-n7)[:20]:
    print(f"{h:4d} norm {n7[h]:6.2f} d {d[h]:6.2f} W9 {W9[0, h]:6.2f} {W9[1, h]:6.2f} b7 {b7[h]:5.2f}")
