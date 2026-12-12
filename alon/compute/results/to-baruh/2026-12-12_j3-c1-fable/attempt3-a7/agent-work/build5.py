"""Pipe units, version 2 (on top of step 3): longer and firmer 'wait' zone in front of pipes 2-4, same 'hold' unit."""
import numpy as np
def fi(ch, row, col): return ch * 49 + row * 7 + col
WP, TP = 5, 6
def build(src="log/steps/03/network.npz", wWP=-1.0, wTP=8.0, theta=0.3, g60=30.0, g7=3.0):
    net = dict(np.load(src))
    W7, b7, W9 = net["7.weight"], net["7.bias"], net["9.weight"]
    W7[WP, :] = 0.0
    W7[WP, fi(60, 5, 6)] = g60      # pipe edge 62-90 px ahead
    W7[WP, fi(7, 5, 6)] = g7        # pipe edge 91-118 px ahead
    b7[WP] = 0.0
    W9[0, WP] = 0.0; W9[1, WP] = wWP
    W7[TP, :] = 0.0
    for f_ in (fi(60, 5, 5), fi(22, 5, 5), fi(62, 4, 4)):
        W7[TP, f_] = 1.0
    b7[TP] = -theta
    W9[0, TP] = 0.0; W9[1, TP] = wTP
    return {k: v.astype(np.float32) for k, v in net.items()}
if __name__ == "__main__":
    np.savez("work/try5.npz", **build())
    print("saved work/try5.npz")
