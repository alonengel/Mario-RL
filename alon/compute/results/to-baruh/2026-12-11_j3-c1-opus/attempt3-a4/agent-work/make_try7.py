"""Step 7 candidate = step 6 network + a 'stuck in the dip between the first two staircases -> press' unit (x ~2226)."""
import numpy as np
UV = 238
def fi(ch, r, c): return ch * 49 + r * 7 + c

def apply(w, dq=0.5, th=8.0):
    w["7.weight"][UV, :] = 0.0
    for f in ((3, 6, 1), (7, 6, 0), (20, 6, 2), (25, 4, 3), (53, 0, 0)):
        w["7.weight"][UV, fi(*f)] = 1.0
    w["7.bias"][UV] = -th
    w["9.weight"][0, UV] = -dq / 2
    w["9.weight"][1, UV] = dq / 2
    return w

UP = 323   # pit 2 only: 'wait one more decision' (bricks above pit 2 are still in view)
def apply_pit2(w, dq=-3.0, th=0.6):
    w["7.weight"][UP, :] = 0.0
    w["7.weight"][UP, fi(7, 2, 0)] = 1.0
    w["7.weight"][UP, fi(43, 1, 5)] = 1.0
    w["7.bias"][UP] = -th
    w["9.weight"][0, UP] = -dq / 2
    w["9.weight"][1, UP] = dq / 2
    return w

if __name__ == "__main__":
    import sys
    dq = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    base = sys.argv[2] if len(sys.argv) > 2 else "<packet>/log/steps/06/network.npz"
    w = {k: v.copy() for k, v in np.load(base).items()}
    w = apply(w, dq)
    if len(sys.argv) > 3:
        w = apply_pit2(w, float(sys.argv[3]))
    np.savez("<packet>/work/try7.npz", **w)
    print("saved work/try7.npz", dq, "from", base)
