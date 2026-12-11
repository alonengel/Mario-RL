"""Step 4 candidate = step 3 network + two landmark units for the goomba pair under the floating block (x~1500).
Conv channel 25 in grid row 3 tracks a landmark of that stretch across the screen: cell (3,2) at x~1425-1455,
(3,1) at x~1445-1480, (3,0) at x~1475-1510 (typical camera)."""
import numpy as np
UW, UG = 418, 319          # dead units reused: 'wait' and 'go'
def fi(ch, r, c): return ch * 49 + r * 7 + c

def apply(w, wait_dq=-2.0, go_dq=1.5):
    w["7.weight"][UW, :] = 0.0
    w["7.weight"][UW, fi(25, 3, 2)] = 4.0
    w["7.weight"][UW, fi(25, 3, 1)] = 4.0
    w["7.weight"][UW, fi(25, 3, 0)] = -4.0
    w["7.weight"][UW, fi(58, 1, 0)] = -4.0   # veto: present at the look-alike stretch x~2000-2070, never at 1425-1475
    w["7.weight"][UW, fi(3, 1, 0)] = -4.0    # veto, same reason
    w["7.bias"][UW] = -1.2
    w["9.weight"][0, UW] = -wait_dq / 2
    w["9.weight"][1, UW] = wait_dq / 2
    if go_dq != 0.0:
        w["7.weight"][UG, :] = 0.0
        w["7.weight"][UG, fi(25, 3, 0)] = 2.0
        w["7.weight"][UG, fi(25, 3, 1)] = -2.0
        w["7.bias"][UG] = -0.2
        w["9.weight"][0, UG] = -go_dq / 2
        w["9.weight"][1, UG] = go_dq / 2
    return w

if __name__ == "__main__":
    import sys
    wd = float(sys.argv[1]) if len(sys.argv) > 1 else -2.0
    gd = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
    w = {k: v.copy() for k, v in np.load("<packet>/log/steps/03/network.npz").items()}
    w = apply(w, wd, gd)
    np.savez("<packet>/work/try4.npz", **w)
    print("saved work/try4.npz", wd, gd)
