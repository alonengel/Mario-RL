"""Step 1: when the screen is not scrolling, prefer the actions that hold 'right'.
Units 349 and 322 are the two most steady 'no scroll' units (about 12-17 each whenever Mario stands still or
moves without the screen scrolling, about 0.5 in normal running). Add 0.07 to their output weights for the four
right actions (R, R+A, R+B, R+A+B)."""
import numpy as np

w = dict(np.load("base.npz"))
W9 = w["9.weight"].copy()
for u in (349, 322):
    for a in (1, 2, 3, 4):
        W9[a, u] += np.float32(0.07)
w["9.weight"] = W9.astype(np.float32)
np.savez("work/try1.npz", **w)
print("saved work/try1.npz; changed entries:", int((W9 != np.load("base.npz")["9.weight"]).sum()))
