"""Step 5 candidate = step 4 network + a 'koopa ahead -> jump now' unit for the only koopa of the level (x ~1640).
Inputs: three landmark features of that stretch (channels 39, 52, 51 at cell (3,2)) plus three features that
respond to a ground object 1-4 tiles ahead (channel 58 at cells (6,0) and (6,1), channel 30 at (4,2)).
Only their sum crosses the threshold, and in the recorded games only at x 1625-1655 (plus rare small values)."""
import numpy as np
UK = 48
def fi(ch, r, c): return ch * 49 + r * 7 + c

def apply(w, dq=2.0, th=2.2):
    w["7.weight"][UK, :] = 0.0
    for f in ((39, 3, 2), (52, 3, 2), (51, 3, 2), (58, 6, 1), (58, 6, 0), (30, 4, 2)):
        w["7.weight"][UK, fi(*f)] = 1.0
    w["7.bias"][UK] = -th
    w["9.weight"][0, UK] = -dq / 2
    w["9.weight"][1, UK] = dq / 2
    return w

if __name__ == "__main__":
    import sys
    dq = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
    base = sys.argv[2] if len(sys.argv) > 2 else "<packet>/log/steps/04/network.npz"
    w = {k: v.copy() for k, v in np.load(base).items()}
    w = apply(w, dq)
    np.savez("<packet>/work/try5.npz", **w)
    print("saved work/try5.npz", dq)
