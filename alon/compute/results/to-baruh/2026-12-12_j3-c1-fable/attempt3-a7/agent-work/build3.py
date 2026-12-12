"""Step 3 (on top of step 2): W2 = hold the 'wait' a moment longer behind a pit (one new unit, row 4)."""
import numpy as np
def fi(ch, row, col): return ch * 49 + row * 7 + col
W2 = 4
def build(src="log/steps/02/network.npz", w=-0.6):
    net = dict(np.load(src))
    W7, b7, W9 = net["7.weight"], net["7.bias"], net["9.weight"]
    W7[W2, :] = 0.0
    W7[W2, fi(19, 5, 2)] = 10.0
    b7[W2] = 0.0
    W9[0, W2] = 0.0; W9[1, W2] = w
    return {k: v.astype(np.float32) for k, v in net.items()}
if __name__ == "__main__":
    np.savez("work/try3.npz", **build())
    print("saved work/try3.npz")
