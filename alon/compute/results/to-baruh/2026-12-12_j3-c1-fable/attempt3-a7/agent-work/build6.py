"""Candidate: step 3 + optional pipe units (v1 / v2) + TG = hold A in the first-Goomba jump (c19[5,0])."""
import sys
import numpy as np
def fi(ch, row, col): return ch * 49 + row * 7 + col
WP, TP, TG = 5, 6, 7
def build(src="log/steps/03/network.npz", pipes="none", wTG=0.7):
    net = dict(np.load(src))
    W7, b7, W9 = net["7.weight"], net["7.bias"], net["9.weight"]
    if pipes in ("v1", "v2"):
        W7[WP, :] = 0.0
        if pipes == "v1":
            W7[WP, fi(60, 5, 6)] = 10.0; wWP = -0.3
        else:
            W7[WP, fi(60, 5, 6)] = 30.0; W7[WP, fi(7, 5, 6)] = 3.0; wWP = -1.0
        b7[WP] = 0.0; W9[0, WP] = 0.0; W9[1, WP] = wWP
        W7[TP, :] = 0.0
        for f_ in (fi(60, 5, 5), fi(22, 5, 5), fi(62, 4, 4)): W7[TP, f_] = 1.0
        b7[TP] = -0.3; W9[0, TP] = 0.0; W9[1, TP] = 8.0
    if wTG:
        W7[TG, :] = 0.0
        W7[TG, fi(19, 5, 0)] = 10.0
        b7[TG] = 0.0; W9[0, TG] = 0.0; W9[1, TG] = wTG
    return {k: v.astype(np.float32) for k, v in net.items()}
if __name__ == "__main__":
    pipes = sys.argv[1]; out = sys.argv[2]
    np.savez(out, **build(pipes=pipes))
    print("saved", out)
