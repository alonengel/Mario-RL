"""Print the exact base 9.weight columns of the stuck units and 9.bias (for the report).
Usage: python work/analysis/stuck/s25_weights.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from slib import base, SHORT  # noqa: E402

w = base()
W9 = w["9.weight"]
print("action      " + " ".join(f"{a:>7s}" for a in SHORT))
for u in (349, 322, 367, 379, 432, 137, 463, 148, 446):
    print(f"W9[:,{u:3d}]  " + " ".join(f"{v:7.4f}" for v in W9[:, u]) + f"   7.bias {w['7.bias'][u]:+.4f}")
print("9.bias      " + " ".join(f"{v:7.4f}" for v in w["9.bias"]))
