"""Read conv1: what does each filter do with Mario (class 3) in the 4 frames, and with the other classes?"""
import numpy as np

np.set_printoptions(linewidth=240, precision=2, suppress=True)
w = dict(np.load("base.npz"))
W1, b1 = w["1.weight"], w["1.bias"]
# relative to "empty": D[k, f, cls] = W1[k, 4f+cls] - W1[k, 4f+0]; base = response on an all-empty neighbourhood
W = W1.reshape(32, 4, 4, 3, 3)  # filter, frame, class, i, j
D = W - W[:, :, :1]
base = b1 + W[:, :, 0].sum(axis=(1, 2, 3))
print("response of each filter to an all-empty 3x3 neighbourhood (before ReLU):")
print(base)
for k in range(32):
    print(f"\nfilter {k}: empty-base {base[k]:+.2f}")
    for cls, name in ((3, "MARIO"), (1, "SOLID"), (2, "ENEMY")):
        rows = []
        for i in range(3):
            rows.append("   ".join(" ".join(f"{D[k, f, cls, i, j]:+5.2f}" for j in range(3)) for f in range(4)))
        print(f"  {name} (frames 0..3, kernel rows top to bottom):")
        for r in rows:
            print("    " + r)
