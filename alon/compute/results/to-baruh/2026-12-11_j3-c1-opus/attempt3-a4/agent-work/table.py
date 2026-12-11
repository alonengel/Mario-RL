"""Per-decision table for chosen episodes and x range: x, action, dQ, and activations of chosen units."""
import sys, numpy as np
sys.path.insert(0, "<packet>/work")
from contrib import load, d
t = load(sys.argv[1])
eps = [int(e) for e in sys.argv[2].split(",")]
lo, hi = int(sys.argv[3]), int(sys.argv[4])
units = [int(u) for u in sys.argv[5].split(",")]
print("x     a  dQ    | " + " ".join(f"{u:>9d}" for u in units) + "   (act*dW9)")
for e in eps:
    m = np.flatnonzero((t["episode"] == e) & (t["x_before"] >= lo) & (t["x_before"] <= hi))
    print(f"--- ep {e}")
    for i in m:
        a = ("r" if t["random"][i] else " ") + str(t["action"][i])
        print(f"{t['x_before'][i]:5d} {a} {t['dq'][i]:+6.2f} | " + " ".join(f"{t['h'][i,u]:4.1f}({t['h'][i,u]*d[u]:+4.1f})" for u in units))
