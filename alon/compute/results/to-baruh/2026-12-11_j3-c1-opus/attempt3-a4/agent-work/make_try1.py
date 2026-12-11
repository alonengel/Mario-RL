"""Step 1 candidate: repurpose dead hidden unit 59 as a 'gap still far ahead' detector that says: don't press A yet.
Inputs: conv feature channel 43 and channel 40 at grid cell (row 6, col 6) = bottom-right of the screen.
Both fire only when the left edge of a gap in the ground is ~4.5-6 tiles ahead of Mario (picture cols 61-69)."""
import numpy as np
U = 59
F43_66 = 43 * 49 + 6 * 7 + 6   # 2155
F40_66 = 40 * 49 + 6 * 7 + 6   # 2008

def apply(w):
    w["7.weight"][U, :] = 0.0
    w["7.weight"][U, F43_66] = 2.0
    w["7.weight"][U, F40_66] = 1.0
    w["7.bias"][U] = -0.4
    w["9.weight"][0, U] = 0.4     # Q[0] (walk) up
    w["9.weight"][1, U] = -0.4    # Q[1] (jump) down  -> dQ weight -0.8
    return w

if __name__ == "__main__":
    w = {k: v.copy() for k, v in np.load("<packet>/base.npz").items()}
    w = apply(w)
    for k in w:
        assert w[k].dtype == np.float32
    np.savez("<packet>/work/try1.npz", **w)
    print("saved work/try1.npz")
