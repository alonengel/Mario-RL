"""Step 1: two hand-made hidden units built on the pit-edge features of conv3 (bottom row of the 7x7 map).
unit 0 = S ("pit ahead but still far: do not jump"), unit 1 = T ("pit close: jump and hold")."""
import numpy as np
def fi(ch, row, col): return ch * 49 + row * 7 + col
S, T = 0, 1
def build(src="base.npz", wS=-0.5, wT=1.0):
    w = dict(np.load(src))
    W7, b7, W9 = w["7.weight"], w["7.bias"], w["9.weight"]
    # S: right edge of the pit at picture columns ~68-80.  ch40[6,6] = right edge (also fires weakly, <=0.28, for a
    # pipe entering the screen); ch43 = pit only (never fires without a pit).  Threshold 28 removes the pipe response.
    W7[S, :] = 0.0
    W7[S, fi(40, 6, 6)] = 100.0
    W7[S, fi(43, 6, 6)] = 60.0
    W7[S, fi(43, 6, 5)] = 12.0
    b7[S] = -28.0
    W9[0, S] = 0.0; W9[1, S] = wS
    # T: pit edge one position further left (ch43 cols 5 and 4), switched off while the right edge is still at col 6
    # (ch40[6,6], ch3[6,6]).
    W7[T, :] = 0.0
    W7[T, fi(43, 6, 5)] = 40.0
    W7[T, fi(43, 6, 4)] = 40.0
    W7[T, fi(40, 6, 6)] = -120.0
    W7[T, fi(3, 6, 6)] = -240.0
    b7[T] = -4.0
    W9[0, T] = 0.0; W9[1, T] = wT
    return {k: v.astype(np.float32) for k, v in w.items()}
if __name__ == "__main__":
    w = build()
    np.savez("work/try1.npz", **w)
    print("saved work/try1.npz")
