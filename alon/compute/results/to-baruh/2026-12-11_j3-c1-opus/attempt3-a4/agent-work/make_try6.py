"""Step 6 candidate = step 5 network + a two-unit 'bump' on the landmark cell c25(3,0) at the goombas under the ? block:
unit A = ReLU(c0 - 0.3) with dQ weight -WA, unit B = ReLU(c0 - 0.5) with dQ weight +WB.
Net: negative while the landmark is entering the cell (c0 0.3-0.6), positive once it is centred (c0 >= ~0.65)."""
import numpy as np
UA, UB = 319, 134
def fi(ch, r, c): return ch * 49 + r * 7 + c

def apply(w, WA=4.0, WB=12.0):
    for u in (UA, UB):
        w["7.weight"][u, :] = 0.0
    w["7.weight"][UA, fi(25, 3, 0)] = 1.0
    w["7.bias"][UA] = -0.3
    w["7.weight"][UB, fi(25, 3, 0)] = 1.0
    w["7.bias"][UB] = -0.5
    for u in (UA, UB):   # same vetoes as unit 418: active at the look-alike stretch x~2000-2080, never at 1425-1510
        w["7.weight"][u, fi(58, 1, 0)] = -4.0
        w["7.weight"][u, fi(3, 1, 0)] = -4.0
        w["7.weight"][u, fi(13, 6, 6)] = -4.0   # staircase entering view at x~2030-2100; never active at 1440-1530
        w["7.weight"][u, fi(50, 6, 6)] = -4.0   # same
    w["9.weight"][0, UA] = WA / 2;  w["9.weight"][1, UA] = -WA / 2
    w["9.weight"][0, UB] = -WB / 2; w["9.weight"][1, UB] = WB / 2
    return w

if __name__ == "__main__":
    import sys
    WA = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
    WB = float(sys.argv[2]) if len(sys.argv) > 2 else 12.0
    w = {k: v.copy() for k, v in np.load("<packet>/log/steps/05/network.npz").items()}
    w = apply(w, WA, WB)
    np.savez("<packet>/work/try6.npz", **w)
    print("saved work/try6.npz", WA, WB)
