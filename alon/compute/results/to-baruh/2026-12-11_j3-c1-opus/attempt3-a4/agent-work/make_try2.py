"""Step 2 candidate = step 1 network + unit 76 as a 'gap at take-off distance -> press / keep A held' detector.
Inputs: conv channels 43 and 40 at grid cell (row 6, col 4): the left edge of a gap ~1-4 tiles ahead of Mario."""
import numpy as np
U2 = 76
def fi(ch, r, c): return ch * 49 + r * 7 + c

def apply(w):
    w["7.weight"][U2, :] = 0.0
    w["7.weight"][U2, fi(43, 6, 4)] = 1.0
    w["7.weight"][U2, fi(40, 6, 4)] = 1.0
    w["7.bias"][U2] = -0.3
    w["9.weight"][0, U2] = -0.6
    w["9.weight"][1, U2] = 0.6     # dQ weight +1.2
    return w

if __name__ == "__main__":
    w = {k: v.copy() for k, v in np.load("<packet>/log/steps/01/network.npz").items()}
    w = apply(w)
    np.savez("<packet>/work/try2.npz", **w)
    print("saved work/try2.npz")
