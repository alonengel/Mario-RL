"""Print 9.weight columns (and 7.weight row norms) of chosen hidden units, and 9.bias.
Usage: python work/analysis/enemies/weights_of.py U1,U2,..."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import base, NAMES  # noqa: E402

w = base()
W, b = w["9.weight"], w["9.bias"]
print("9.bias:", " ".join(f"{NAMES[a]}={b[a]:+.4f}" for a in range(12)))
for u in map(int, sys.argv[1].split(",")):
    print(f"unit {u}: 7.weight row L2 {np.linalg.norm(w['7.weight'][u]):.3f} 7.bias {w['7.bias'][u]:+.4f} | 9.weight col:",
          " ".join(f"{NAMES[a]}={W[a, u]:+.4f}" for a in range(12)))
