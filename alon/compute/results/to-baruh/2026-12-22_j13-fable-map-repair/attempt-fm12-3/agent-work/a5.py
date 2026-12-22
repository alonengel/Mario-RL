import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
w = load_w()
W1, b1 = w["1.weight"], w["1.bias"]
# energy per (frame, class) for each conv1 filter
E = np.abs(W1).sum(axis=(2, 3)).reshape(32, 4, 4)   # filter, frame, class
print("conv1: sum|w| per frame (rows=filters), then per class [empty solid enemy mario]")
for f in range(32):
    print(f"f{f:2d} b={b1[f]:+.2f} frame:", E[f].sum(1), " class:", E[f].sum(0))
