"""Step 3 candidate = step 2 network + unit 285 as a 'gap at medium distance -> release / don't press yet' detector.
Inputs: conv channels 43 and 40 at grid cell (row 6, col 5): gap edge at picture columns ~52-60."""
import numpy as np
U3 = 285
def fi(ch, r, c): return ch * 49 + r * 7 + c

def apply(w, dq=-2.0):
    w["7.weight"][U3, :] = 0.0
    w["7.weight"][U3, fi(43, 6, 5)] = 2.0
    w["7.weight"][U3, fi(40, 6, 5)] = 1.0
    w["7.bias"][U3] = -0.6
    w["9.weight"][0, U3] = -dq / 2
    w["9.weight"][1, U3] = dq / 2
    return w

if __name__ == "__main__":
    import sys
    dq = float(sys.argv[1]) if len(sys.argv) > 1 else -2.0
    w = {k: v.copy() for k, v in np.load("<packet>/log/steps/02/network.npz").items()}
    w = apply(w, dq)
    np.savez("<packet>/work/try3.npz", **w)
    print("saved work/try3.npz with dQ weight", dq)
