"""Network 1: always run right (B held); A is held ~80% of the time, released in narrow pseudo-random bands.

Nothing is known yet about the 32 code numbers, so no number is given a meaning here.
z = sum_i s_i * code_i with a fixed sign pattern s (even index +1, odd index -1).
Layer 1 + layer 2 fold z into a fine triangle wave (period 0.05 in z); Q[3] (right+B) beats Q[4] (right+A+B)
only on the top 20% of every tooth, so A is released for about 1 decision in 5, at moments that change with
any small change of the picture.
"""
import numpy as np

w = dict(np.load("base.npz"))
for k in ("1.weight", "1.bias", "3.weight", "3.bias", "5.weight", "5.bias"):
    w[k] = np.zeros_like(w[k])

s = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(32)], dtype=np.float32)

# layer 1: 200 units ReLU(z - b_j), b_j = -20 + 0.2 j  -> u = triangle wave of z with teeth of height 0.2
N1, H1 = 200, 0.2
a1 = np.array([1.0] + [2.0 * (-1) ** j for j in range(1, N1)], dtype=np.float32)
for j in range(N1):
    w["1.weight"][j] = s
    w["1.bias"][j] = -(-20.0 + H1 * j)

# layer 2: 8 units ReLU(u - d_m), d_m = 0.025 m -> T2 = triangle wave of u with teeth of height 0.025
N2, H2 = 8, 0.025
a2 = np.array([1.0] + [2.0 * (-1) ** m for m in range(1, N2)], dtype=np.float32)
for m in range(N2):
    w["3.weight"][m, :N1] = a1
    w["3.bias"][m] = -H2 * m

# output: Q[4] = 0 (right + A + B), Q[3] = 100 * (T2 - 0.8 * 0.025) (right + B), every other action -10
K = 100.0
w["5.weight"][3, :N2] = K * a2
w["5.bias"][:] = -10.0
w["5.bias"][4] = 0.0
w["5.bias"][3] = -K * 0.8 * H2

for k in w:
    w[k] = w[k].astype(np.float32)
np.savez("work/try1.npz", **w)

# check of the construction on random codes (not game data): fraction of A, and that only actions 3 / 4 are chosen
rng = np.random.default_rng(0)
c = rng.standard_normal((20000, 32)).astype(np.float32)
h1 = np.maximum(c @ w["1.weight"].T + w["1.bias"], 0)
h2 = np.maximum(h1 @ w["3.weight"].T + w["3.bias"], 0)
q = h2 @ w["5.weight"].T + w["5.bias"]
act = q.argmax(1)
print("actions chosen:", np.unique(act, return_counts=True))
print("T2 range:", (h2[:, :N2] @ a2).min(), (h2[:, :N2] @ a2).max())
