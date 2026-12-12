"""Step 6: step 3 (no pipe units) + TG = hold A in the first-Goomba jump, switched off behind a pit."""
import numpy as np
def fi(ch, row, col): return ch * 49 + row * 7 + col
TG = 7
def build(src="log/steps/03/network.npz", wTG=0.7, inh=30.0):
    net = dict(np.load(src))
    W7, b7, W9 = net["7.weight"], net["7.bias"], net["9.weight"]
    W7[TG, :] = 0.0
    W7[TG, fi(19, 5, 0)] = 10.0
    for f_ in (fi(33, 6, 0), fi(33, 6, 1), fi(19, 5, 1), fi(37, 6, 0)):     # pit-edge features: a pit is just behind Mario
        W7[TG, f_] = -inh
    b7[TG] = 0.0; W9[0, TG] = 0.0; W9[1, TG] = wTG
    return {k: v.astype(np.float32) for k, v in net.items()}
if __name__ == "__main__":
    np.savez("work/try7.npz", **build())
    print("saved work/try7.npz")
