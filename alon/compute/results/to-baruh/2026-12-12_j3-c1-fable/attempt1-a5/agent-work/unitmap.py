"""Where does a hidden unit get its input from?  python work/unitmap.py CALL UNIT idx idx ...
Prints for each frame the 7x7 map of sum_ch W7[u,ch,r,c]*feat[ch,r,c] and the largest single terms."""
import sys
import numpy as np

call, u = sys.argv[1], int(sys.argv[2])
frames = [int(v) for v in sys.argv[3:]]
w = dict(np.load("base.npz"))
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
P = np.load(f"work/pos_{call}.npz")
W = w["7.weight"][u].reshape(64, 7, 7)
b = w["7.bias"][u]
d9 = w["9.weight"][1, u] - w["9.weight"][0, u]
print(f"unit {u}: bias {b:.3f}, d9 {d9:.3f}, |W| mean {np.abs(W).mean():.4f}")
for i in frames:
    f = Fz["feat"][i].astype(np.float32).reshape(64, 7, 7)
    terms = W * f
    M = terms.sum(0)
    print(f"--- frame {i}: x {t['x_before'][i]} act {t['action'][i]} mario row {P['row'][i]} col {P['col'][i]} {'air' if P['air'][i] else 'walk'}"
          f"  preact {M.sum() + b:.2f} (recorded hidden {float(t['hidden'][i, u]):.2f})")
    for r in range(7):
        print("   " + " ".join(f"{v:6.2f}" for v in M[r]))
    flat = np.argsort(-np.abs(terms).ravel())[:10]
    print("   top terms: " + "  ".join(f"ch{k // 49}[{k % 49 // 7},{k % 7}]={terms.ravel()[k]:+.2f}" for k in flat))
