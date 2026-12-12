"""Step 4 (on top of step 3): pipes 2-4 -- 'wait' just before the pipe and 'hold A' while rising towards it."""
import numpy as np
def fi(ch, row, col): return ch * 49 + row * 7 + col
WP, TP = 5, 6
def build(src="log/steps/03/network.npz", wWP=-0.3, wTP=8.0, theta=0.3):
    net = dict(np.load(src))
    W7, b7, W9 = net["7.weight"], net["7.bias"], net["9.weight"]
    # WP: left edge of a tall pipe about 70-90 px ahead (c60[5,6]): do not start a jump yet, let go of A
    W7[WP, :] = 0.0
    W7[WP, fi(60, 5, 6)] = 10.0
    b7[WP] = 0.0
    W9[0, WP] = 0.0; W9[1, WP] = wWP
    # TP: pipe edge about 30-62 px ahead (c60[5,5], c22[5,5], c62[4,4]): keep A pressed
    W7[TP, :] = 0.0
    for f_ in (fi(60, 5, 5), fi(22, 5, 5), fi(62, 4, 4)):
        W7[TP, f_] = 1.0
    b7[TP] = -theta
    W9[0, TP] = 0.0; W9[1, TP] = wTP
    return {k: v.astype(np.float32) for k, v in net.items()}
if __name__ == "__main__":
    np.savez("work/try4.npz", **build())
    print("saved work/try4.npz")
