"""Step 2 (on top of step 1): later hand-over at the pits, longer hold, and "wait after a pit"."""
import numpy as np
def fi(ch, row, col): return ch * 49 + row * 7 + col
S, T, SB, S2 = 0, 1, 2, 3
def build(src="log/steps/01/network.npz", wSB=-2.0, wS2=-0.2):
    w = dict(np.load(src))
    W7, b7, W9 = w["7.weight"], w["7.bias"], w["9.weight"]
    # T: add the pit feature c19[5,6] so the hold lasts until the pit edge is ~9 columns further left
    W7[T, fi(19, 5, 6)] = 30.0
    b7[T] = -7.0
    # SB: "pit edge still in the col-5 zone": keep waiting. Pure channel 43 (never active without a pit).
    W7[SB, :] = 0.0
    W7[SB, fi(43, 6, 5)] = 400.0
    b7[SB] = -176.0
    W9[0, SB] = 0.0; W9[1, SB] = wSB
    # S2: a pit just behind Mario (its right edge at picture columns ~25-42): stay on the ground.
    W7[S2, :] = 0.0
    for f_ in (fi(43, 6, 0), fi(43, 6, 1), fi(40, 6, 0), fi(40, 6, 1)):
        W7[S2, f_] = 60.0
    b7[S2] = -36.0
    W9[0, S2] = 0.0; W9[1, S2] = wS2
    return {k: v.astype(np.float32) for k, v in w.items()}
if __name__ == "__main__":
    np.savez("work/try2.npz", **build())
    print("saved work/try2.npz")
